import torch
import torch.nn as nn
import torch.nn.functional as F
from overdrive.modeling.backbone import Backbone
from overdrive.modeling.dense_head import DenseHead
from overdrive.modeling.meta_arch import Detector
from overdrive.modeling.neck import Neck
from overdrive.modeling.postprocessing import detector_postprocess

from dino.modeling.denoising import CDNQueryGenerator

__all__ = ["DINO"]


class DINO(Detector):
    """
    support DINO (https://arxiv.org/abs/2203.03605).
    """

    def __init__(
        self,
        *,
        backbone: Backbone,
        neck: Neck | None = None,
        position_embedding: nn.Module,
        transformer: nn.Module,
        box_head: DenseHead,
        denoising_generator: CDNQueryGenerator,
        num_queries: int = 900,
        num_feature_levels: int = 4,
        pixel_mean: list[float],
        pixel_std: list[float],
    ):
        super().__init__()

        if not isinstance(backbone, Backbone):
            raise TypeError(f"Expected backbone to be a Backbone instance, but got {type(backbone).__name__}.")

        if neck is not None and not isinstance(neck, Neck):
            raise TypeError(f"Expected neck to be a Neck instance, but got {type(neck).__name__}.")

        if not isinstance(box_head, DenseHead):
            raise TypeError(f"Expected box_head to be a DenseHead instance, but got {type(box_head).__name__}.")

        if num_queries != transformer.num_queries:
            raise ValueError("DINO and transformer query counts must agree")

        self.num_queries = num_queries
        self.backbone = backbone
        self.neck = neck
        self.position_embedding = position_embedding
        self.transformer = transformer
        self.box_head = box_head
        self.denoising_generator = denoising_generator
        self.num_feature_levels = num_feature_levels
        self.embed_dim = transformer.embed_dim

        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(-1, 1, 1), False)

        self.init_weights()

    def init_weights(self):
        self.box_head.init_weights()

    def forward(self, batched_inputs: list[dict[str, torch.Tensor]]):
        images = self.preprocess_image(batched_inputs)

        features = self.backbone(images.tensor)
        if self.with_neck:
            features = self.neck(features)

        N, _, H, W = images.tensor.size()
        image_masks = images.tensor.new_ones(N, H, W)
        for image_id, (h, w) in enumerate(images.image_sizes):
            image_masks[image_id, :h, :w] = 0

        # the position embedding, the padding mask and the valid ratios of every input feature level
        feature_masks = []
        valid_ratios = []
        position_embeddings = []
        spatial_shapes = []
        for in_feature in self.transformer.in_features:
            feat = features[in_feature]
            mask = F.interpolate(image_masks[None], size=feat.shape[-2:]).to(torch.bool)[0]
            feature_masks.append(mask.flatten(1))
            position_embeddings.append(self.position_embedding(mask))
            height, width = mask.shape[-2:]
            valid_width = (~mask[:, 0, :]).sum(1).float() / width
            valid_height = (~mask[:, :, 0]).sum(1).float() / height
            valid_ratios.append(torch.stack((valid_width, valid_height), -1))
            spatial_shapes.append([feat.shape[-2], feat.shape[-1]])

        spatial_shapes = image_masks.new_tensor(spatial_shapes, dtype=torch.long)
        # the start index of each level in the flattened features
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        valid_ratios = torch.stack(valid_ratios, 1)
        # (bs, sum(h_lvl * w_lvl)), where non-zero values represent ignored positions
        feature_masks = torch.cat(feature_masks, 1)

        gt_instances = None
        dn_label_query = None
        dn_bbox_query = None
        dn_mask = None
        dn_label_dependency = None
        metadata = None
        if self.training:
            if "instances" not in batched_inputs[0]:
                raise KeyError("Instance annotations are missing in training!")

            gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
            dn_label_query, dn_bbox_query, dn_mask, metadata = self.denoising_generator(gt_instances)
            # Keep the embedding in the graph when DN is disabled or this rank has no GT.
            dn_label_dependency = self.denoising_generator.label_embedding.weight.sum() * 0.0

        hidden_states, references, enc_scores, enc_boxes = self.transformer(
            features=features,
            position_embeddings=position_embeddings,
            key_padding_mask=feature_masks,
            valid_ratios=valid_ratios,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            box_head=self.box_head,
            dn_label_query=dn_label_query,
            dn_bbox_query=dn_bbox_query,
            dn_mask=dn_mask,
            dn_label_dependency=dn_label_dependency,
        )
        cls_scores, bbox_preds = self.box_head(hidden_states, references)

        if self.training:
            return self.box_head.loss(cls_scores, bbox_preds, gt_instances, enc_scores, enc_boxes, metadata)
        else:
            results = self.box_head.inference(cls_scores, bbox_preds, images.image_sizes)
            processed_results = []
            for result, inputs, image_size in zip(results, batched_inputs, images.image_sizes, strict=True):
                height = inputs.get("height", image_size[0])
                width = inputs.get("width", image_size[1])
                result = detector_postprocess(result, height, width, transforms=inputs.get("transforms"))
                processed_results.append({"instances": result})
            return processed_results

    def export_onnx(self, tensors):
        raise NotImplementedError("DINO ONNX export is not implemented")
