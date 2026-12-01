import math

import torch
import torch.nn as nn
from overdrive.layers import FFN
from overdrive.layers import MLP
from overdrive.layers import get_norm
from overdrive.layers import inverse_sigmoid
from overdrive.layers import weight_init
from overdrive.ops import MultiScaleDeformableAttention
from torch.utils import checkpoint

from dino.modeling.dense_head import DINOHead

__all__ = [
    "DINOTransformer",
    "DINOTransformerDecoder",
    "DINOTransformerEncoder",
]


def box_position_embedding(boxes: torch.Tensor, num_feats: int):
    """
    Encode normalized CXCYWH boxes in the DINO order (y, x, w, h).
    """
    frequencies = torch.arange(num_feats, device=boxes.device, dtype=torch.float32)
    frequencies = 10000 ** (2 * torch.div(frequencies, 2, rounding_mode="floor") / num_feats)
    angles = boxes[..., [1, 0, 2, 3], None] * (2 * math.pi) / frequencies
    return torch.stack((angles[..., 0::2].sin(), angles[..., 1::2].cos()), dim=-1).flatten(-3)


class DINOTransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_levels: int = 4,
        num_points: int = 4,
        attn_dropout: float = 0.0,
        feedforward_channels: int = 2048,
        ffn_dropout: float = 0.0,
        norm: str | dict = "LN",
        activation: str | dict = "ReLU",
    ):
        super().__init__()

        self.attn = MultiScaleDeformableAttention(embed_dim=embed_dim, num_heads=num_heads, num_levels=num_levels, num_points=num_points, dropout=attn_dropout, batch_first=True)
        self.norm1 = get_norm(norm, embed_dim)
        self.ffn = FFN(embed_dim, feedforward_channels, embed_dim, activation=activation, drop=ffn_dropout)
        self.norm2 = get_norm(norm, embed_dim)

    def forward(
        self,
        query: torch.Tensor,
        query_pos: torch.Tensor,
        key_padding_mask: torch.Tensor,
        reference_points: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
    ):
        query = self.norm1(
            self.attn(
                query=query,
                value=query,
                query_pos=query_pos,
                key_padding_mask=key_padding_mask,
                reference_points=reference_points,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
            )
        )
        return self.norm2(query + self.ffn(query))


class DINOTransformerEncoder(nn.Module):
    """
    Multi-scale DINO encoder, composed directly from deformable attention and FFNs.
    """

    def __init__(
        self,
        num_layers: int = 6,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_levels: int = 4,
        num_points: int = 4,
        attn_dropout: float = 0.0,
        feedforward_channels: int = 2048,
        ffn_dropout: float = 0.0,
        norm: str | dict = "LN",
        activation: str | dict = "ReLU",
        use_checkpoint: bool = False,
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_feature_levels = num_levels
        self.use_checkpoint = use_checkpoint
        layers = [
            DINOTransformerEncoderLayer(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_levels=num_levels,
                num_points=num_points,
                attn_dropout=attn_dropout,
                feedforward_channels=feedforward_channels,
                ffn_dropout=ffn_dropout,
                norm=norm,
                activation=activation,
            )
            for _ in range(num_layers)
        ]
        self.layers = nn.ModuleList(layers)

    @staticmethod
    def get_reference_points(spatial_shapes: torch.Tensor, valid_ratios: torch.Tensor):
        references = []
        for level, (height, width) in enumerate(spatial_shapes.tolist()):
            y, x = torch.meshgrid(
                torch.arange(height, device=valid_ratios.device, dtype=torch.float32) + 0.5,
                torch.arange(width, device=valid_ratios.device, dtype=torch.float32) + 0.5,
                indexing="ij",
            )
            coordinates = torch.stack((x, y), -1).reshape(1, -1, 2)
            scale = valid_ratios[:, level] * valid_ratios.new_tensor([width, height])
            references.append(coordinates / scale[:, None].clamp(min=1e-6))
        return torch.cat(references, 1)[:, :, None] * valid_ratios[:, None]

    def forward(
        self,
        query: torch.Tensor,
        query_pos: torch.Tensor,
        key_padding_mask: torch.Tensor,
        reference_points: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
    ):
        for layer in self.layers:
            if self.use_checkpoint:
                query = checkpoint.checkpoint(layer, query, query_pos, key_padding_mask, reference_points, spatial_shapes, level_start_index, use_reentrant=False)
            else:
                query = layer(query, query_pos, key_padding_mask, reference_points, spatial_shapes, level_start_index)
        return query


class DINOTransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_levels: int = 4,
        num_points: int = 4,
        attn_dropout: float = 0.0,
        feedforward_channels: int = 2048,
        ffn_dropout: float = 0.0,
        norm: str | dict = "LN",
        activation: str | dict = "ReLU",
    ):
        super().__init__()

        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=attn_dropout, batch_first=True)
        self.norm1 = get_norm(norm, embed_dim)
        self.cross_attn = MultiScaleDeformableAttention(embed_dim=embed_dim, num_heads=num_heads, num_levels=num_levels, num_points=num_points, dropout=attn_dropout, batch_first=True)
        self.norm2 = get_norm(norm, embed_dim)
        self.ffn = FFN(embed_dim, feedforward_channels, embed_dim, activation=activation, drop=ffn_dropout)
        self.norm3 = get_norm(norm, embed_dim)

    def forward(
        self,
        query: torch.Tensor,
        value: torch.Tensor,
        query_pos: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
        reference_points: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
        self_attn_mask: torch.Tensor | None = None,
        cross_attn_mask: torch.Tensor | None = None,
    ):
        positioned_query = query + query_pos
        attended = self.self_attn(positioned_query, positioned_query, query, attn_mask=self_attn_mask, key_padding_mask=key_padding_mask, need_weights=False)[0]
        query = self.norm1(query + attended)
        query = self.norm2(
            self.cross_attn(
                query=query,
                value=value,
                query_pos=query_pos,
                key_padding_mask=cross_attn_mask,
                reference_points=reference_points,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
            )
        )
        return self.norm3(query + self.ffn(query))


class DINOTransformerDecoder(nn.Module):
    """
    Dynamic anchor queries and Look Forward Twice reference refinement.
    """

    def __init__(
        self,
        num_layers: int = 6,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_levels: int = 4,
        num_points: int = 4,
        attn_dropout: float = 0.0,
        feedforward_channels: int = 2048,
        ffn_dropout: float = 0.0,
        norm: str | dict = "LN",
        activation: str | dict = "ReLU",
        use_checkpoint: bool = False,
    ):
        super().__init__()

        if embed_dim % 4 != 0:
            raise ValueError("embed_dim must be divisible by four for box positional encoding")

        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_feature_levels = num_levels
        self.use_checkpoint = use_checkpoint
        layers = [
            DINOTransformerDecoderLayer(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_levels=num_levels,
                num_points=num_points,
                attn_dropout=attn_dropout,
                feedforward_channels=feedforward_channels,
                ffn_dropout=ffn_dropout,
                norm=norm,
                activation=activation,
            )
            for _ in range(num_layers)
        ]
        self.layers = nn.ModuleList(layers)
        self.ref_point_head = MLP(embed_dim * 2, embed_dim, embed_dim, activation="ReLU")
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        query: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor,
        reference_points: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
        valid_ratios: torch.Tensor,
        reg_branches: nn.ModuleList,
        self_attn_mask: torch.Tensor | None = None,
        query_padding_mask: torch.Tensor | None = None,
    ):
        if reference_points.shape[-1] != 4 or reg_branches is None:
            raise ValueError("DINO requires four-dimensional reference boxes and regression branches")

        states, references = [], [reference_points]
        for layer_id, layer in enumerate(self.layers):
            reference_input = reference_points[:, :, None] * torch.cat((valid_ratios, valid_ratios), -1)[:, None]
            query_pos = self.ref_point_head(box_position_embedding(reference_input[:, :, 0], num_feats=self.embed_dim // 2))
            layer_kwargs = dict(
                value=value,
                query_pos=query_pos,
                key_padding_mask=query_padding_mask,
                reference_points=reference_input,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                self_attn_mask=self_attn_mask,
                cross_attn_mask=key_padding_mask,
            )
            if self.use_checkpoint:
                query = checkpoint.checkpoint(layer, query, use_reentrant=False, **layer_kwargs)
            else:
                query = layer(query, **layer_kwargs)
            refined = (reg_branches[layer_id](query) + inverse_sigmoid(reference_points, eps=1e-3)).sigmoid()
            # Attention in the next layer stops gradients through coordinates, while its
            # prediction loss also supervises this layer's refinement (Look Forward Twice).
            reference_points = refined.detach()
            references.append(refined)
            states.append(self.norm(query))
        return torch.stack(states), references


class DINOTransformer(nn.Module):
    """
    Independent DINO transformer and multi-scale feature preparation.
    """

    def __init__(self, in_features: list[str], encoder: DINOTransformerEncoder, decoder: DINOTransformerDecoder, num_queries: int = 900):
        super().__init__()

        if encoder.embed_dim != decoder.embed_dim:
            raise ValueError("encoder and decoder embedding dimensions must agree")
        if len(in_features) != encoder.num_feature_levels or len(in_features) != decoder.num_feature_levels:
            raise ValueError("input feature count must agree with encoder and decoder attention levels")
        if min(encoder.num_layers, decoder.num_layers) < 1:
            raise ValueError("encoder and decoder must each have at least one layer")

        self.in_features = in_features
        self.encoder = encoder
        self.decoder = decoder
        self.embed_dim = encoder.embed_dim
        self.num_feature_levels = len(in_features)
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

        # Restore radial sampling offsets after the generic transformer initialization.
        for module in self.modules():
            if isinstance(module, MultiScaleDeformableAttention):
                module.init_weights()

        self.num_queries = num_queries
        self.query_embed = nn.Embedding(num_queries, self.embed_dim)
        self.level_embed = nn.Parameter(torch.empty(self.num_feature_levels, self.embed_dim))
        self.memory_trans_fc = nn.Linear(self.embed_dim, self.embed_dim)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dim)
        weight_init.xavier_uniform_fill(self.memory_trans_fc)
        nn.init.xavier_uniform_(self.query_embed.weight)
        nn.init.normal_(self.level_embed)

    def flatten_features(
        self,
        features: dict[str, torch.Tensor],
        position_embeddings: list[torch.Tensor],
        level_embed: torch.Tensor,
    ):
        flattened = []
        positions = [], []
        for level, name in enumerate(self.in_features):
            flattened.append(features[name].flatten(2).transpose(1, 2))
            positions.append(position_embeddings[level].flatten(2).transpose(1, 2) + level_embed[level])
        return torch.cat(flattened, 1), torch.cat(positions, 1)

    def gen_encoder_output_proposals(
        self,
        memory: torch.Tensor,
        memory_mask: torch.Tensor | None,
        spatial_shapes: torch.Tensor,
    ):
        """
        Seed normalized boxes at valid feature centers with level-dependent sizes.
        """
        batch_size = memory.shape[0]
        proposals, offset = [], 0
        for level, (height, width) in enumerate(spatial_shapes.tolist()):
            if memory_mask is None:
                scale = memory.new_tensor([width, height]).view(1, 1, 1, 2)
            else:
                mask = memory_mask[:, offset : offset + height * width].reshape(batch_size, height, width)
                scale = torch.stack(((~mask[:, 0, :]).sum(1), (~mask[:, :, 0]).sum(1)), -1)[:, None, None]
            y, x = torch.meshgrid(
                torch.arange(height, device=memory.device, dtype=torch.float32),
                torch.arange(width, device=memory.device, dtype=torch.float32),
                indexing="ij",
            )
            centers = (torch.stack((x, y), -1)[None].expand(batch_size, -1, -1, -1) + 0.5) / scale.clamp(min=1)
            sizes = torch.full_like(centers, 0.05 * 2**level)
            proposals.append(torch.cat((centers, sizes), -1).reshape(batch_size, -1, 4))
            offset += height * width
        proposals = torch.cat(proposals, 1)
        valid = ((proposals > 0.01) & (proposals < 0.99)).all(-1)
        if memory_mask is not None:
            valid = valid & ~memory_mask
        # Replace invalid boxes before logit to avoid evaluating log on out-of-range coordinates.
        logits = torch.logit(proposals.masked_fill(~valid[..., None], 0.5)).masked_fill(~valid[..., None], torch.inf)
        output_memory = self.memory_trans_norm(self.memory_trans_fc(memory.masked_fill(~valid[..., None], 0)))
        return output_memory, logits

    def forward(
        self,
        features: dict[str, torch.Tensor],
        position_embeddings: list[torch.Tensor],
        key_padding_mask: torch.Tensor,
        valid_ratios: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
        box_head: DINOHead,
        dn_label_query: torch.Tensor | None = None,
        dn_bbox_query: torch.Tensor | None = None,
        dn_mask: torch.Tensor | None = None,
        dn_label_dependency: torch.Tensor | None = None,
    ):
        """
        Encode features, select proposals, prepare DN queries and decode.

        DN queries and the attention mask are generated by DINO. The optional
        zero-valued dependency keeps the DN label embedding in the query graph.
        Return decoder states/references and encoder scores/boxes for supervision.
        """
        feat_flatten, pos_embed_flatten = self.flatten_features(features, position_embeddings, self.level_embed)
        encoder_reference_points = self.encoder.get_reference_points(spatial_shapes, valid_ratios)
        memory = self.encoder(
            query=feat_flatten,
            query_pos=pos_embed_flatten,
            key_padding_mask=key_padding_mask,
            reference_points=encoder_reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
        )

        num_queries = self.num_queries
        output_memory, proposals = self.gen_encoder_output_proposals(memory, key_padding_mask, spatial_shapes)
        valid = torch.isfinite(proposals).all(-1)
        if (valid.sum(1) < num_queries).any():
            raise ValueError(f"DINO needs at least {num_queries} valid encoder proposals per image; use larger images or fewer queries")

        enc_scores = box_head.cls_branches[-1](output_memory)
        enc_boxes_unact = box_head.reg_branches[-1](output_memory) + proposals

        topk = enc_scores.max(-1).values.masked_fill(~valid, -torch.inf).topk(num_queries, dim=1).indices
        enc_scores = enc_scores.gather(1, topk.unsqueeze(-1).expand(-1, -1, box_head.num_classes))
        boxes_unact = enc_boxes_unact.gather(1, topk.unsqueeze(-1).expand(-1, -1, 4))

        # Encoder supervision retains gradients; decoder anchors stop them at selection.
        enc_boxes = boxes_unact.sigmoid()
        reference_points = boxes_unact.detach()

        query = self.query_embed.weight.unsqueeze(0).expand(memory.shape[0], -1, -1)

        if dn_label_query is not None:
            query = torch.cat((dn_label_query, query), dim=1)
            reference_points = torch.cat((dn_bbox_query, reference_points), dim=1)

        if dn_label_dependency is not None:
            query = query + dn_label_dependency

        reference_points = reference_points.sigmoid()

        hidden_states, references = self.decoder(
            query=query,
            value=memory,
            key_padding_mask=key_padding_mask,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            reg_branches=box_head.reg_branches,
            self_attn_mask=dn_mask,
        )
        return hidden_states, references, enc_scores, enc_boxes
