import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .encoder import Res50Encoder


class AttentionMatching(nn.Module):
    def __init__(self, feature_dim=512, seq_len=2048):
        super(AttentionMatching, self).__init__()
        self.fc_spt = nn.Sequential(
            nn.Linear(seq_len, seq_len // 10),
            nn.ReLU(),
            nn.Linear(seq_len // 10, seq_len),
        )
        self.fc_qry = nn.Sequential(
            nn.Linear(seq_len, seq_len // 10),
            nn.ReLU(),
            nn.Linear(seq_len // 10, seq_len),
        )
        self.fc_fusion = nn.Sequential(
            nn.Linear(seq_len * 2, seq_len // 5),
            nn.ReLU(),
            nn.Linear(seq_len // 5, 2 * seq_len),
        )
        self.sigmoid = nn.Sigmoid()

    def correlation_matrix(self, spt_fg_fts, qry_fg_fts):
        """
        Calculates the correlation matrix between the spatial foreground features and query foreground features.

        Args:
            spt_fg_fts (torch.Tensor): The spatial foreground features.
            qry_fg_fts (torch.Tensor): The query foreground features.

        Returns:
            torch.Tensor: The cosine similarity matrix. Shape: [1, 1, N].
        """

        spt_fg_fts = F.normalize(spt_fg_fts, p=2, dim=1)  # shape [1, 512, 2048]
        qry_fg_fts = F.normalize(qry_fg_fts, p=2, dim=1)  # shape [1, 512, 2048]

        cosine_similarity = torch.sum(spt_fg_fts * qry_fg_fts, dim=1, keepdim=True)  # shape: [1, 1, N]

        return cosine_similarity

    def forward(self, spt_fg_fts, qry_fg_fts, band):
        """
        Args:
            spt_fg_fts (torch.Tensor): Spatial foreground features.
            qry_fg_fts (torch.Tensor): Query foreground features.
            band (str): Band type, either 'low', 'high', or other.
        """

        spt_proj = F.relu(self.fc_spt(spt_fg_fts))  # shape: [1, 512, 2048]
        qry_proj = F.relu(self.fc_qry(qry_fg_fts))  # shape: [1, 512, 2048]

        similarity_matrix = self.sigmoid(self.correlation_matrix(spt_fg_fts, qry_fg_fts))

        if band == 'low' or band == 'high':
            weighted_spt = (1 - similarity_matrix) * spt_proj  # shape: [1, 512, 2048]
            weighted_qry = (1 - similarity_matrix) * qry_proj  # shape: [1, 512, 2048]
        else:
            weighted_spt = similarity_matrix * spt_proj  # shape: [1, 512, 2048]
            weighted_qry = similarity_matrix * qry_proj  # shape: [1, 512, 2048]

        combined = torch.cat((weighted_spt, weighted_qry), dim=2)  # shape: [1, 1024, 2048]
        fused_tensor = F.relu(self.fc_fusion(combined))  # shape: [1, 512, 2048]

        return fused_tensor


class DenseSpatialMatching(nn.Module):
    def __init__(self, feature_dim):
        super(DenseSpatialMatching, self).__init__()
        self.head = 8
        self.scale = (feature_dim // self.head) ** -0.5
        # Query: Preserve original characteristics (retain target domain details)
        self.Q_proj = nn.Conv2d(feature_dim, feature_dim, 1)
        # Key/Value: Project onto a domain-invariant space.
        self.KV_struct_proj = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim // 2, 1),
            nn.InstanceNorm2d(feature_dim // 2, eps=1e-6),  # Remove style statistics
            nn.ReLU(),
            nn.Conv2d(feature_dim // 2, feature_dim, 1)
        )

        self.V_proj = nn.Conv2d(feature_dim, feature_dim, 1)
        self.out_proj = nn.Conv2d(feature_dim, feature_dim, 1)

    def forward(self, qry_fts_2d, spt_fts_2d):
        B, C, H, W = qry_fts_2d.shape
        N = H * W

        # Query: Use original query features
        Q = self.Q_proj(qry_fts_2d).view(B, self.head, C // self.head, N).permute(0, 1, 3, 2)

        # Key/Value: Project onto a domain-invariant structural space.
        spt_struct = self.KV_struct_proj(spt_fts_2d)  # [B, C, H, W]
        K = spt_struct.view(B, self.head, C // self.head, N)
        V = self.V_proj(spt_struct).view(B, self.head, C // self.head, N).permute(0, 1, 3, 2)

        # Attention calculation (now based on domain-agnostic features)
        attention_scores = torch.matmul(Q, K) * self.scale
        attention_weights = F.softmax(attention_scores, dim=-1)

        # aggregation
        attended_fts_1d = torch.matmul(attention_weights, V)
        attended_fts_2d = attended_fts_1d.permute(0, 1, 3, 2).reshape(B, C, H, W)

        F_spatial_matched = self.out_proj(attended_fts_2d) + qry_fts_2d

        return F_spatial_matched  # [B, C, H, W]


class DualStreamMatching(nn.Module):
    def __init__(self, feature_dim=512, N=2048):
        super(DualStreamMatching, self).__init__()
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.mid_band_matching = AttentionMatching(feature_dim, N)
        self.spatial_matching = DenseSpatialMatching(feature_dim)

        self.adapt_pooling_1d = nn.AdaptiveAvgPool1d(N)
        self.N = N
        self.N_side = int(np.sqrt(N * 2))  # 64

    def forward(self, spt_fg_fts_in_2d, qry_fg_fts_in_2d, spt_fg_fts_in_1d, qry_fg_fts_in_1d):
        """
        Args:
            spt_fg_fts_in_2d, qry_fg_fts_in_2d: 2D Features (List of Tensors: [1, C, H', W'])
            spt_fg_fts_in_1d, qry_fg_fts_in_1d: 1D Features (List of Tensors: [1, C, N])

        Returns:
            tuple: (F_freq_mid_matched, F_spatial_matched)
        """
        # way=1, shot=1, query=1
        spt_2d = spt_fg_fts_in_2d[0][0]  # (1, C, H', W')
        qry_2d = qry_fg_fts_in_2d[0]  # (1, C, H', W')

        spt_1d = spt_fg_fts_in_1d[0][0]  # (1, C, N_orig)
        qry_1d = qry_fg_fts_in_1d[0]  # (1, C, N_orig)

        # Handle empty features (N_orig = 0)
        # 1. Correct empty input for 1D frequency-domain streams
        # Check if the sequence length N_orig is 0
        if qry_1d.shape[2] == 0:
            # If empty, fill with a zero vector to make its length at least 1.
            # (B, C, N) -> (B, C, N+1)
            qry_1d = F.pad(qry_1d, (0, 1))

        # 2. Handle empty input for 2D time-domain streams
        # 2D features (B, C, H, W): check if H or W is 0
        if qry_2d.shape[2] == 0 or qry_2d.shape[3] == 0:
            # If it is empty, fill it with a 1x1 zero matrix so that its shape is (1, C, 1, 1)
            qry_2d = torch.zeros((1, qry_2d.shape[1], 1, 1), device=qry_2d.device)
            # Note: The time-domain stream subsequently applies AdaptiveAvgPool2d(64, 64) to qry_2d; a 1x1 zero vector is a safe input.

        # 1. Frequency-domain matching (using 1D input)
        spt_fg_fts = self.adapt_pooling_1d(spt_1d)  # (1, 512, 2048)
        qry_fg_fts = self.adapt_pooling_1d(qry_1d)  # (1, 512, 2048)
        spt_fg_fts_mid = self.filter_frequency_bands(spt_fg_fts)
        qry_fg_fts_mid = self.filter_frequency_bands(qry_fg_fts)
        F_freq_mid_matched = self.mid_band_matching(spt_fg_fts_mid, qry_fg_fts_mid, 'mid')  # (1, 512, 4096)

        # 2. Spatial-domain matching (using 2D input)
        # Ensure the 2D feature map is 64x64 (if not, apply AdaptiveAvgPool2d)
        H_in, W_in = qry_2d.shape[-2:]
        if H_in != self.N_side or W_in != self.N_side:
            adapt_pooling_2d = nn.AdaptiveAvgPool2d((self.N_side, self.N_side)).to(qry_2d.device)
            spt_2d = adapt_pooling_2d(spt_2d)
            qry_2d = adapt_pooling_2d(qry_2d)

        F_spatial_matched_2d = self.spatial_matching(qry_2d, spt_2d)
        F_spatial_matched = F_spatial_matched_2d.view(
            F_spatial_matched_2d.shape[0], F_spatial_matched_2d.shape[1], -1
        )

        return F_freq_mid_matched, F_spatial_matched

    def filter_frequency_bands(self, tensor, cutoff=0.3):
        """
        Filters the input tensor into low, mid, and high frequency bands.

        Args:
            tensor (torch.Tensor): The input tensor to be filtered.
            cutoff (float, optional): The cutoff value for frequency band filtering.

        Returns:
            torch.Tensor: The mid frequency band of the input tensor.
        """
        tensor = tensor.float()
        tensor, H, W, N = self.reshape_to_square(tensor)
        B, C, _, _ = tensor.shape

        max_radius = np.sqrt((H // 2) ** 2 + (W // 2) ** 2)
        low_cutoff = max_radius * cutoff
        high_cutoff = max_radius * (1 - cutoff)

        fft_tensor = torch.fft.fftshift(torch.fft.fft2(tensor, dim=(-2, -1)), dim=(-2, -1))

        def create_filter(shape, low_cutoff, high_cutoff, mode='band', device=self.device):
            rows, cols = shape
            center_row, center_col = rows // 2, cols // 2

            y, x = torch.meshgrid(torch.arange(rows, device=device), torch.arange(cols, device=device), indexing='ij')
            distance = torch.sqrt((y - center_row) ** 2 + (x - center_col) ** 2)

            mask = torch.zeros((rows, cols), dtype=torch.float32, device=device)

            if mode == 'low':
                mask[distance <= low_cutoff] = 1
            elif mode == 'high':
                mask[distance >= high_cutoff] = 1
            elif mode == 'band':
                mask[(distance > low_cutoff) & (distance < high_cutoff)] = 1

            return mask

        mid_pass_filter = create_filter((H, W), low_cutoff, high_cutoff, mode='band')[None, None, :, :]
        mid_freq_fft = fft_tensor * mid_pass_filter
        mid_freq_tensor = torch.fft.ifft2(torch.fft.ifftshift(mid_freq_fft, dim=(-2, -1)), dim=(-2, -1)).real
        mid_freq_tensor = mid_freq_tensor.view(B, C, H * W)[:, :, :N]

        return mid_freq_tensor

    def reshape_to_square(self, tensor):
        """
        Reshapes a tensor to a square shape.

        Args:
            tensor (torch.Tensor): The input tensor of shape (B, C, N), where B is the batch size,
                C is the number of channels, and N is the number of elements.

        Returns:
            tuple: A tuple containing:
                - square_tensor (torch.Tensor): The reshaped tensor of shape (B, C, side_length, side_length),
                  where side_length is the length of each side of the square tensor.
                - side_length (int): The length of each side of the square tensor.
                - side_length (int): The length of each side of the square tensor.
                - N (int): The original number of elements in the input tensor.
        """
        B, C, N = tensor.shape
        side_length = int(np.ceil(np.sqrt(N)))
        padded_length = side_length ** 2

        padded_tensor = torch.zeros((B, C, padded_length), device=tensor.device)
        padded_tensor[:, :, :N] = tensor

        square_tensor = padded_tensor.view(B, C, side_length, side_length)

        return square_tensor, side_length, side_length, N


class CrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim):
        super(CrossAttentionFusion, self).__init__()
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, Q_feature, K_feature):
        B, C, N = Q_feature.shape

        Q_feature = Q_feature.permute(0, 2, 1)  # (B, N, C)
        K_feature = K_feature.permute(0, 2, 1)  # (B, N, C)

        Q = self.query(Q_feature)
        K = self.key(K_feature)
        V = self.value(K_feature)

        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(C, dtype=torch.float32))
        attention_weights = self.softmax(attention_scores)

        attended_features = torch.matmul(attention_weights, V)
        attended_features = attended_features.permute(0, 2, 1)  # (B, C, N)

        return attended_features


class DSF(nn.Module):  # CA based Dual Stream Fusion
    def __init__(self, feature_dim=512):
        super(DSF, self).__init__()
        # Enhancing Frequency-Domain Features Using Spatial Features
        self.CA_freq_to_spatial = CrossAttentionFusion(feature_dim)
        # Enhancement of spatial features using frequency-domain features
        self.CA_spatial_to_freq = CrossAttentionFusion(feature_dim)
        # Final Fusion Layer
        self.fusion_proj = nn.Conv1d(feature_dim * 2, feature_dim, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, F_freq_mid_matched, F_spatial_matched):
        # 1. Frequency-domain features derive information from the spatial domain (Q=F_freq, K/V=F_spatial)
        F_freq_enhanced = self.CA_freq_to_spatial(F_freq_mid_matched, F_spatial_matched)
        # 2. Spatial features extracting information from the frequency domain (Q=F_spatial, K/V=F_freq)
        F_spatial_enhanced = self.CA_spatial_to_freq(F_spatial_matched, F_freq_mid_matched)
        F_freq_fused = F_freq_mid_matched + F_freq_enhanced
        F_spatial_fused = F_spatial_matched + F_spatial_enhanced
        combined = torch.cat([F_freq_fused, F_spatial_fused], dim=1)  # (B, 2C, N)
        F_fused = self.relu(self.fusion_proj(combined))  # (B, C, N)

        return F_fused



class FewShotSeg(nn.Module):

    def __init__(self, args):
        super().__init__()

        # Encoder
        self.encoder = Res50Encoder(replace_stride_with_dilation=[True, True, False],
                                    pretrained_weights="COCO")  # or "ImageNet"
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.args = args
        self.scaler = 20.0
        self.criterion = nn.NLLLoss(ignore_index=255, weight=torch.FloatTensor([0.1, 1.0]).cuda())

        self.N = 2048
        self.DSM = DualStreamMatching(feature_dim=512, N=self.N)
        self.DualFusion = DSF(feature_dim=512)

        # SCL Contrastive Learning Parameters
        self.lambda_scl = args['lambda_scl']  # Weight of the SCL loss
        self.scl_temperature = args['temperature']  # Temperature coefficient of SCL loss

    def forward(self, supp_imgs, supp_mask, qry_imgs, qry_mask, opt, train=False):
        """
        Args:
            supp_imgs: support images
                way x shot x [B x 3 x H x W], list of lists of tensors
            fore_mask: foreground masks for support images
                way x shot x [B x H x W], list of lists of tensors
            back_mask: background masks for support images
                way x shot x [B x H x W], list of lists of tensors
            qry_imgs: query images
                N x [B x 3 x H x W], list of tensors  (1, 3, 257, 257)
            qry_mask: label
                N x 2 x H x W, tensor
        """
        self.n_ways = len(supp_imgs)
        self.n_shots = len(supp_imgs[0])
        self.n_queries = len(qry_imgs)
        assert self.n_ways == 1  # for now only one-way, because not every shot has multiple sub-images
        assert self.n_queries == 1

        qry_bs = qry_imgs[0].shape[0]
        supp_bs = supp_imgs[0][0].shape[0]
        img_size = supp_imgs[0][0].shape[-2:]

        supp_mask = torch.stack([torch.stack(way, dim=0) for way in supp_mask],
                                dim=0).view(supp_bs, self.n_ways, self.n_shots, *img_size)  # B x Wa x Sh x H x W
        # Feature Extracting With ResNet Backbone
        imgs_concat = torch.cat([torch.cat(way, dim=0) for way in supp_imgs]
                                + [torch.cat(qry_imgs, dim=0), ], dim=0)
        img_fts, tao = self.encoder(imgs_concat)

        supp_fts = img_fts[:self.n_ways * self.n_shots * supp_bs].view(  # B x Wa x Sh x C x H' x W'
            supp_bs, self.n_ways, self.n_shots, -1, *img_fts.shape[-2:])
        qry_fts = img_fts[self.n_ways * self.n_shots * supp_bs:].view(  # B x N x C x H' x W'
            qry_bs, self.n_queries, -1, *img_fts.shape[-2:])

        # Get threshold #
        self.t = tao[self.n_ways * self.n_shots * supp_bs:]  # t for query features
        self.thresh_pred = [self.t for _ in range(self.n_ways)]

        self.t_ = tao[:self.n_ways * self.n_shots * supp_bs]  # t_ for support features
        self.thresh_pred_ = [self.t_ for _ in range(self.n_ways)]

        outputs_qry = []
        coarse_loss = torch.zeros(1).to(self.device)
        scl_loss = torch.zeros(1).to(self.device)
        total_loss = torch.zeros(1).to(self.device)
        for epi in range(supp_bs):

            """
            supp_fts[[epi], way, shot]: (B, C, H, W) 
            """

            if supp_mask[[0], 0, 0].max() > 0.:

                spt_fts_ = [[self.getFeatures(supp_fts[[epi], way, shot], supp_mask[[epi], way, shot])
                             for shot in range(self.n_shots)] for way in range(self.n_ways)]
                spt_fg_proto = self.getPrototype(spt_fts_)

                # ===== CPG module =====
                qry_pred = torch.stack(
                    [self.getPred(qry_fts[way], spt_fg_proto[way], self.thresh_pred[way])
                     for way in range(self.n_ways)], dim=1)  # N x Wa x H' x W'

                qry_pred_coarse = F.interpolate(qry_pred, size=img_size, mode='bilinear', align_corners=True)

                if train:
                    # ***** SCL loss *****
                    qry_fts_single = qry_fts[0]  # (1, C, H', W') -> fts[0] is query features
                    qry_fts_single = qry_fts_single.squeeze(0)  # C x H' x W'
                    qry_mask_pseudo = qry_mask.squeeze(1).squeeze(0)  # H x W
                    scl_loss = self.calculate_scl_loss(qry_fts_single, qry_mask_pseudo, self.scl_temperature)
                    log_qry_pred_coarse = torch.cat([1 - qry_pred_coarse, qry_pred_coarse], dim=1).log()

                    coarse_loss = self.criterion(log_qry_pred_coarse, qry_mask)
                    total_loss = coarse_loss + self.lambda_scl * scl_loss

                # ===== FSCM =====
                spt_fg_fts_1d = [[self.get_fg_1d(supp_fts[way][shot], supp_mask[[0], way, shot])
                                  for shot in range(self.n_shots)] for way in range(self.n_ways)]  # (1, 512, N)
                qry_fg_fts_1d = [self.get_fg_1d(qry_fts[way], qry_pred_coarse[epi])
                                 for way in range(self.n_ways)]  # (1, 512, N)

                spt_fg_fts_2d = [[self.get_fg_2d(supp_fts[way][shot], supp_mask[[0], way, shot])
                                  for shot in range(self.n_shots)] for way in range(self.n_ways)]
                qry_fg_fts_2d = [self.get_fg_2d(qry_fts[way], qry_pred_coarse[epi].unsqueeze(0))
                                 for way in range(self.n_ways)]  # (1, 512, H', W')

                # n_ways=1, n_shots=1
                spt_fg_fts_in_2d = spt_fg_fts_2d
                qry_fg_fts_in_2d = qry_fg_fts_2d

                spt_fg_fts_in_1d = spt_fg_fts_1d
                qry_fg_fts_in_1d = qry_fg_fts_1d

                # 1. Dual-Stream Matching (DSM)
                F_freq_mid_matched, F_spatial_matched = self.DSM(
                    spt_fg_fts_in_2d, qry_fg_fts_in_2d,  # 2D Features for Spatial Stream
                    spt_fg_fts_in_1d, qry_fg_fts_in_1d,  # 1D Features for Frequency Stream
                )

                # 2. Multimodal Fusion (FusionModule)
                fused_fg_fts = self.DualFusion(F_freq_mid_matched, F_spatial_matched)  # (1, C, N)

                # 3. Calculate the final prototype (using fused features)
                fg_proto = [self.get_proto_new(fused_fg_fts)]

                pred = torch.stack(
                    [self.getPred(qry_fts[way], fg_proto[way], self.thresh_pred[way])
                     for way in range(self.n_ways)], dim=1)  # N x Wa x H' x W'

                pred_up = F.interpolate(pred, size=img_size, mode='bilinear', align_corners=True)
                pred = torch.cat((1.0 - pred_up, pred_up), dim=1)
                outputs_qry.append(pred)

            else:
                # ===== acquiesce prototypical network =====
                supp_fts_ = [[self.getFeatures(supp_fts[[epi], way, shot], supp_mask[[epi], way, shot])
                              for shot in range(self.n_shots)] for way in range(self.n_ways)]
                fg_prototypes = self.getPrototype(supp_fts_)  # the coarse foreground

                qry_pred = torch.stack(
                    [self.getPred(qry_fts[epi], fg_prototypes[way], self.thresh_pred[way])
                     for way in range(self.n_ways)], dim=1)  # N x Wa x H' x W'

                # Combine predictions of different feature maps #
                qry_pred_up = F.interpolate(qry_pred, size=img_size, mode='bilinear', align_corners=True)
                preds = torch.cat((1.0 - qry_pred_up, qry_pred_up), dim=1)

                outputs_qry.append(preds)

        output_qry = torch.stack(outputs_qry, dim=1)
        output_qry = output_qry.view(-1, *output_qry.shape[2:])

        if train:
            return output_qry, total_loss, coarse_loss, scl_loss
        else:
            return output_qry

    def getPred(self, fts, prototype, thresh):
        """
        Calculate the distance between features and prototypes

        Args:
            fts: input features
                expect shape: N x C x H x W
            prototype: prototype of one semantic class
                expect shape: 1 x C
        """

        sim = -F.cosine_similarity(fts, prototype[..., None, None], dim=1) * self.scaler
        pred = 1.0 - torch.sigmoid(0.5 * (sim - thresh))

        return pred

    def getFeatures(self, fts, mask):
        """
        Extract foreground and background features via masked average pooling

        Args:
            fts: input features, expect shape: 1 x C x H' x W'
            mask: binary mask, expect shape: 1 x H x W
        """

        fts = F.interpolate(fts, size=mask.shape[-2:], mode='bilinear')

        # masked fg features
        masked_fts = torch.sum(fts * mask[None, ...], dim=(-2, -1)) \
                     / (mask[None, ...].sum(dim=(-2, -1)) + 1e-5)  # 1 x C

        return masked_fts

    def getPrototype(self, fg_fts):
        """
        Average the features to obtain the prototype

        Args:
            fg_fts: lists of list of foreground features for each way/shot
                expect shape: Wa x Sh x [1 x C]
            bg_fts: lists of list of background features for each way/shot
                expect shape: Wa x Sh x [1 x C]
        """

        n_ways, n_shots = len(fg_fts), len(fg_fts[0])
        fg_prototypes = [torch.sum(torch.cat([tr for tr in way], dim=0), dim=0, keepdim=True) / n_shots for way in
                         fg_fts]  ## concat all fg_fts

        return fg_prototypes

    def get_fg_1d(self, fts, mask):

        """
        :param fts: (1, C, H', W')
        :param mask: (1, H, W)
        :return:
        """

        mask = torch.round(mask)
        fts = F.interpolate(fts, size=mask.shape[-2:], mode='bilinear')

        mask = mask.unsqueeze(1).bool()
        result_list = []

        for batch_id in range(fts.shape[0]):
            tmp_tensor = fts[batch_id]
            tmp_mask = mask[batch_id]

            foreground_features = tmp_tensor[:, tmp_mask[0]]

            if foreground_features.shape[1] == 1:
                foreground_features = torch.cat((foreground_features, foreground_features), dim=1)

            result_list.append(foreground_features)

        foreground_features = torch.stack(result_list)

        return foreground_features

    def get_fg_2d(self, fts, mask):
        """
        Extracts foreground features from the 2D feature map while preserving the
        spatial structure. Background regions are masked out (set to zero).
        :param fts: Input features, expected shape: (B, C, H', W')
        :param mask: Binary mask, expected shape: (B, H, W) or (1, B, H, W)
        :return: Foreground features with 2D structure preserved (B, C, H', W').
        """
        B, C, H_prime, W_prime = fts.shape

        # Ensure the mask is always in 4D (B, 1, H, W) format
        # 1. Handle mask dimensions
        if mask.dim() == 3:
            mask_4d = mask.float().unsqueeze(1)
        elif mask.dim() == 4 and mask.shape[1] == 1:
            mask_4d = mask.float()
        elif mask.dim() == 4 and mask.shape[1] != 1:
            mask_4d = mask[:, 0:1, :, :].float()
        else:
            raise ValueError(f"get_fg_2d received mask with unexpected dimensions: {mask.shape}")

        # 2. Resize the mask to the feature map dimensions (H', W')
        # fts.shape[-2:] returns (H', W'), which is correct for the size parameter.
        mask_resized = F.interpolate(
            mask_4d,
            size=(H_prime, W_prime),
            mode='nearest'
        ).bool()

        # 3. Extract foreground features:
        # mask_resized is (B, 1, H', W'), fts is (B, C, H', W').
        # Ensure mask_resized remains float to perform multiplication.
        fg_fts_2d = fts * mask_resized.float()

        return fg_fts_2d

    def get_proto_new(self, fts):
        """
        :param fts:  (1, 512, N)
        :return: 1, 512, 1
        """
        N = fts.size(2)
        proto = torch.sum(fts, dim=2) / (N + 1e-5)

        return proto

    def calculate_scl_loss(self, fts, mask, temperature):
        """
        Calculate the Supervised Contrastive Loss (SCL). Compare only foreground categories (excluding background k=0).
        Args:
            fts (torch.Tensor): Query features (C x H' x W').
            mask (torch.Tensor): Query label (H x W).
            temperature (float): Temperature coefficient.

        Returns:
            torch.Tensor: SCL Loss
        """
        # 1, 2, 3: 降采样、展平、筛选前景样本
        C, H_prime, W_prime = fts.shape
        downsampled_mask = F.interpolate(mask.float().unsqueeze(0).unsqueeze(0),
                                         size=(H_prime, W_prime), mode='nearest').squeeze().long()

        fts_flat = fts.permute(1, 2, 0).reshape(-1, C)  # N x C
        labels_flat = downsampled_mask.reshape(-1)  # N
        fts_norm = F.normalize(fts_flat, p=2, dim=1)

        foreground_indices = (labels_flat != 0).nonzero(as_tuple=True)[0]

        if len(foreground_indices) < 2:
            return torch.tensor(0.0, device=fts.device)

        fts_fg = fts_norm[foreground_indices]  # N_fg x C
        labels_fg = labels_flat[foreground_indices]  # N_fg

        # 4. Compute the similarity matrix between foreground samples (N_fg x N_fg)
        sim_fg = torch.matmul(fts_fg, fts_fg.transpose(0, 1)) / temperature

        # 5. Construct positive sample mask (label_i == label_j, excluding self-similarity)
        labels_eq = (labels_fg.unsqueeze(1) == labels_fg.unsqueeze(0)).float()
        mask_diag_removed = 1.0 - torch.eye(sim_fg.size(0), device=fts.device)
        labels_eq = labels_eq * mask_diag_removed

        # 6. Computing Numerically Stable SCL Loss (NLL Form)
        log_prob_matrix = F.log_softmax(sim_fg, dim=1)
        num_positives = labels_eq.sum(dim=1)
        log_prob_pos = log_prob_matrix * labels_eq
        sum_log_prob_pos = log_prob_pos.sum(dim=1)
        num_positives = torch.clamp(num_positives, min=1e-8)
        per_sample_loss = -sum_log_prob_pos / num_positives

        # The final loss is the average across all anchors.
        loss = per_sample_loss.mean()

        return loss
