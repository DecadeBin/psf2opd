import time


import torchvision.transforms.functional as TF

import torch

from torch.nn.modules.utils import _pair, _quadruple
from torchvision import transforms
import os
# from torchmetrics import StructuralSimilarityIndexMeasure as SSIM
from zernike_fit import *
from scipy.io import savemat,loadmat
import copy
cuda_num = 0
torch.cuda.set_device(cuda_num)
from PIL import Image

# 计算 SSIM
# ssim = SSIM(data_range=1.0, kernel_size=3, sigma=1.5, k1=0.01, k2=0.03).cuda()


def wiener_deconvolution_conv(blurred, kernel, flip=False, NSR_weight=0.5):
    """
    使用给定的卷积核对模糊图像进行维纳反卷积。
    参数:
    blurred (torch.Tensor): 模糊图像张量，形状为 [1, c, h, w]。
    kernel (torch.Tensor): 卷积核张量，形状为 [1, 1, k, k]。
    noise_level (float): 图像中的噪声水平。
    返回:
    torch.Tensor: 反卷积后的图像张量，形状为 [1, c, h, w]。
    """
    # 确保输入张量为浮点类型以提高精度
    # 计算噪声功率谱
    # kernel = kernal2image_size(kernel, blurred)

    B, C, H, W = blurred.shape
    K = kernel.shape[-1]
    pad = K // 2  # 保持输出尺寸与输入相同
    # 1. 填充输入和核到 (H + K -1, W + K -1)
    # blurred = F.pad(blurred, (0, K - 1, 0, K - 1))  # [B, C, H+K-1, W+K-1]
    blurred = F.pad(blurred, (pad, pad, pad, pad))  # [B, C, H+K-1, W+K-1]
    kernel = torch.flip(kernel, [-2, -1])  # 翻转核 + 填充
    kernel = F.pad(kernel, (0, W - 1, 0, H - 1))

    # kernel = F.pad(kernel, (pad, W - 1 - pad, pad, H - 1 - pad))

    median_filter = MedianPool2d(kernel_size=3, padding=1)(blurred, mean=True)
    diff = median_filter - blurred
    # 已知假设原始图像和假设的噪声后，计算NSR
    blurred_fft = torch.fft.fft2(blurred)
    N = torch.fft.fft2(diff)  # assumed
    S = blurred_fft.abs() ** 2
    N = N.abs() ** 2
    NSR = N / S * NSR_weight

    # kernel = torch.fft.fftshift(kernel)

    # 计算模糊图像的傅里叶变换

    kernel_fft = torch.fft.fft2(kernel)

    # 计算卷积核的功率谱密度（PSD）
    kernel_psd = torch.abs(kernel_fft) ** 2
    # plot3(blurred_fft.abs(),kernel_fft.abs(),kernel_psd.abs())

    wiener_filter = kernel_fft.conj() / (kernel_psd + NSR + 1e-8)

    # 应用维纳滤波器进行反卷积
    deconvolved_fft = blurred_fft * wiener_filter

    # 计算反卷积后的图像
    deconvolved = torch.fft.ifft2(deconvolved_fft).real

    return deconvolved[..., :H, :W]  # [..., pad:H + pad, pad:W + pad]#


class MedianPool2d(nn.Module):
    """ Median pool (usable as median filter when stride=1) module.

    Args:
         kernel_size: size of pooling kernel, int or 2-tuple
         stride: pool stride, int or 2-tuple
         padding: pool padding, int or 4-tuple (l, r, t, b) as in pytorch F.pad
         same: override padding and enforce same padding, boolean
    """

    def __init__(self, kernel_size=3, stride=1, padding=0, same=False):
        super(MedianPool2d, self).__init__()
        self.k = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _quadruple(padding)  # convert to l, r, t, b
        self.same = same

    def _padding(self, x):
        if self.same:
            ih, iw = x.size()[2:]
            if ih % self.stride[0] == 0:
                ph = max(self.k[0] - self.stride[0], 0)
            else:
                ph = max(self.k[0] - (ih % self.stride[0]), 0)
            if iw % self.stride[1] == 0:
                pw = max(self.k[1] - self.stride[1], 0)
            else:
                pw = max(self.k[1] - (iw % self.stride[1]), 0)
            pl = pw // 2
            pr = pw - pl
            pt = ph // 2
            pb = ph - pt
            padding = (pl, pr, pt, pb)
        else:
            padding = self.padding
        return padding

    def forward(self, x, mean=False):
        # using existing pytorch functions and tensor ops so that we get autograd,
        # would likely be more efficient to implement from scratch at C/Cuda level
        x = F.pad(x, self._padding(x), mode='reflect')
        x = x.unfold(2, self.k[0], self.stride[0]).unfold(3, self.k[1], self.stride[1])
        if mean == True:
            x = x.contiguous().view(x.size()[:4] + (-1,)).mean(dim=-1)
        else:
            x = x.contiguous().view(x.size()[:4] + (-1,)).median(dim=-1)[0]

        return x


def tv_loss_45(image):
    """
    计算图像的45°方向TV损失（Total Variation Loss along diagonals）。

    参数:
    image (torch.Tensor): 输入图像张量，形状为 [b, c, h, w].

    返回:
    torch.Tensor: 45°方向TV损失值。
    """
    # 计算左上-右下对角线方向的差分
    diff_diag1 = image[..., 1:, 1:] - image[..., :-1, :-1]  # 右下方像素 - 当前像素

    # 计算右上-左下对角线方向的差分
    diff_diag2 = image[..., 1:, :-1] - image[..., :-1, 1:]  # 左下方像素 - 当前像素

    # 计算绝对值的总和
    tv_loss_value = torch.sum(torch.abs(diff_diag1)) + torch.sum(torch.abs(diff_diag2))

    return tv_loss_value


def op_zernike(zernike, Zernike_loss, weight_sensi, iter_max=100):
    zernike_iter = nn.Parameter(zernike.clone(), requires_grad=True)
    optimizer = torch.optim.AdamW([zernike_iter], lr=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, eta_min=0)
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.9)

    for i in range(iter_max):
        loss_sensitive = weight_sensi * Zernike_loss.cal_zernike_loss(zernike_iter, 1, 0.1)

        if loss_sensitive != 0:
            (loss_sensitive).backward()
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
            zernike_iter.data = Zernike_loss.coff_clamp(zernike_iter.data)
        else:
            break
    print('loss_sensitive: ', loss_sensitive)

    return zernike_iter.data, loss_sensitive.data


def per_dimension_clipping(grad, max_norm=1.0):
    # grad形状 [f,c,num]
    grad_norm = torch.norm(grad, dim=-1, keepdim=True)
    grad = torch.where(grad_norm > max_norm, grad * (max_norm / (grad_norm + 1e-6)), grad)

    # for i in range(grad.size(-1)):
    #     dim_grad = grad[..., i]
    #     norm = torch.norm(dim_grad)
    #     if norm > max_norm:
    #         grad[..., i] = dim_grad * (max_norm / (norm + 1e-6))
    return grad



def wiener_filter_para(_input_blur):
    # 均值滤波后，将差值作为噪声信息，然后计算方差比值
    median_filter = MedianPool2d(kernel_size=3, padding=1)(_input_blur)
    diff = median_filter - _input_blur
    num = (diff.shape[2] * diff.shape[2])
    mean_n = torch.sum(diff, (2, 3), keepdim=True) / num
    var_n = torch.sum((diff - mean_n) * (diff - mean_n), (2, 3), keepdim=True) / (num - 1)
    mean_input = torch.sum(_input_blur, (2, 3), keepdim=True) / num
    var_s2 = (torch.sum((_input_blur - mean_input) * (_input_blur - mean_input), (2, 3), keepdim=True) / (num - 1))
    NSR = var_n / var_s2  # * 8.0 / 3.0 / 10.0
    # NSR = NSR.view(-1,1,1,1)
    return NSR


def wiener_filter_para_fre(_input_blur):
    # 均值滤波后，将差值作为噪声信息，然后计算方差比值
    median_filter = MedianPool2d(kernel_size=3, padding=1)(_input_blur)
    diff = median_filter - _input_blur
    # 已知假设原始图像和假设的噪声后，计算NSR
    S = torch.fft.fft2(_input_blur)  # "unknown"
    N = torch.fft.fft2(diff)  # assumed
    S = S.abs() ** 2
    N = N.abs() ** 2
    NSR = N / S
    return NSR


def plot3(array1, array2, array3, array4, save=False, path='', i=0):
    # 生成一些示例数据
    min_c = 0
    max_c = 3

    array1 = array1[0][min_c:max_c].permute(1, 2, 0).data.cpu().numpy()
    array2 = array2[0][min_c:max_c].permute(1, 2, 0).data.cpu().numpy()
    array3 = array3[0][min_c:max_c].permute(1, 2, 0).data.cpu().numpy()
    array4 = array4[0][min_c:max_c].permute(1, 2, 0).data.cpu().numpy()

    # array1 = array1[0].permute(1, 2, 0).data.cpu().numpy()
    # array2 = array2[0].permute(1, 2, 0).data.cpu().numpy()
    # array3 = array3[0].permute(1, 2, 0).data.cpu().numpy()
    # array4 = array4[0].permute(1, 2, 0).data.cpu().numpy()

    array1 = array1 - array1.min()
    array1 /= array1.max()

    array2 = array2 - array2.min()
    array2 /= array2.max()

    array3 = array3 - array3.min()
    array3 /= array3.max()

    array4 = array4 - array4.min()
    array4 /= array4.max()

    # 创建一个图形对象和三个子图
    fig, axs = plt.subplots(1, 4, figsize=(20, 5))

    # 在第一个子图中显示第一个数组
    axs[0].imshow(array1, cmap='gray')
    axs[0].set_title('Array 1')

    # 在第二个子图中显示第二个数组
    axs[1].imshow(array2, cmap='gray')
    axs[1].set_title('Array 2')

    # 在第三个子图中显示第三个数组
    axs[2].imshow(array3, cmap='gray')
    axs[2].set_title('Array 3')

    axs[3].imshow(array4, cmap='gray')
    axs[3].set_title('Array 4')
    # 调整布局并显示图形
    plt.tight_layout()
    if save == False:
        plt.show()
    else:
        plt.savefig(path + str(i) + '.png')


def wiener_deconvolution(blurred, kernel):
    """
    使用给定的卷积核对模糊图像进行维纳反卷积。
    参数:
    blurred (torch.Tensor): 模糊图像张量，形状为 [1, c, h, w]。
    kernel (torch.Tensor): 卷积核张量，形状为 [1, 1, k, k]。
    noise_level (float): 图像中的噪声水平。
    返回:
    torch.Tensor: 反卷积后的图像张量，形状为 [1, c, h, w]。
    """
    # 确保输入张量为浮点类型以提高精度
    # 计算噪声功率谱
    # kernel = kernel2image_size(kernel, blurred)
    median_filter = MedianPool2d(kernel_size=3, padding=1)(blurred)
    diff = median_filter - blurred
    # 已知假设原始图像和假设的噪声后，计算NSR
    S = torch.fft.fft2(blurred)  # "unknown"
    N = torch.fft.fft2(diff)  # assumed
    S = S.abs() ** 2
    N = N.abs() ** 2
    NSR = N / S

    kernel = torch.fft.fftshift(kernel)

    # 计算模糊图像的傅里叶变换
    blurred_fft = torch.fft.fft2(blurred)

    kernel_fft = torch.fft.fft2(kernel)

    # 计算卷积核的功率谱密度（PSD）
    kernel_psd = torch.abs(kernel_fft) ** 2
    # plot3(blurred_fft.abs(),kernel_fft.abs(),kernel_psd.abs())

    wiener_filter = kernel_fft.conj() / (kernel_psd + NSR + 1e-8)

    # 应用维纳滤波器进行反卷积
    deconvolved_fft = blurred_fft * wiener_filter

    # 计算反卷积后的图像
    deconvolved = torch.fft.ifft2(deconvolved_fft).real

    return deconvolved


def cross_channel_gradient_prior(images):
    """
    计算跨通道梯度一致性先验损失
    Args:
        images: 输入图像张量 [B, C, H, W]
    Returns:
        loss: 每个样本的损失值 [B]
    """
    # Sobel滤波器初始化
    sobel_x = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]],
                           dtype=images.dtype, device=images.device)
    sobel_y = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
                           dtype=images.dtype, device=images.device)

    # 扩展滤波器维度 [out_channels, in_channels/groups, H, W]
    sobel_x = sobel_x.view(1, 1, 3, 3).repeat(images.size(1), 1, 1, 1)  # [C,1,3,3]
    sobel_y = sobel_y.view(1, 1, 3, 3).repeat(images.size(1), 1, 1, 1)

    # 计算各通道梯度 [1](@ref)
    gx = F.conv2d(images, sobel_x, padding=1, groups=images.size(1))  # [B,C,H,W]
    gy = F.conv2d(images, sobel_y, padding=1, groups=images.size(1))

    # 梯度幅值计算
    grad_magnitude = torch.sqrt(gx.pow(2) + gy.pow(2) + 1e-6)  # 防止零梯度

    # 跨通道方差计算
    channel_variance = torch.var(grad_magnitude, dim=1)  # [B,H,W]

    # 空间维度平均
    loss = torch.mean(channel_variance, dim=(1, 2))  # [B]

    return loss.sum(), grad_magnitude


def kernel2image_size(kernel, img):
    b, c, h, w = img.shape
    _, _, k_h, k_w = kernel.shape
    # 这里直接使用我提供的卷积核，而不是额外再卷积一个。
    k_gaussian = kernel  # roll_half_hw(fft_conv2d(k_arr, gaussian))
    k_gaussian = k_gaussian / (k_gaussian).sum(dim=(-2, -1), keepdim=True)  # normalize kernel to energy=1
    # 计算需要填充的大小
    pad_h = (h - k_h) // 2
    pad_w = (w - k_w) // 2

    # 使用 pad 函数在 k_gaussian 周围补零
    kernel_arr = F.pad(k_gaussian, (pad_w, w - k_w - pad_w, pad_h, h - k_h - pad_h), mode='constant', value=0)
    return kernel_arr


def show_psf_fft(PSF_imaging, squr=False, showfre=False, save=False, save_path=None,title = None):
    img_size = PSF_imaging.shape[-1] * 5
    im = torch.zeros((PSF_imaging.shape[0], PSF_imaging.shape[1], img_size, img_size))
    im[:, :, :PSF_imaging.shape[-1], :PSF_imaging.shape[-1]] = PSF_imaging
    if showfre == True:
        fre = torch.log(1 + torch.abs(torch.fft.fftshift(torch.fft.fft2(im))))
    else:
        fre = PSF_imaging
    if squr == True:
        col = int(PSF_imaging.shape[0] ** 0.5)
        row = col
    else:
        col = PSF_imaging.shape[0]
        row = 1
    fre = fre.detach().cpu()
    fig, axs = plt.subplots(col, row, figsize=(row * 3, col * 3))
    for c in range(col):
        if row == 1:
            axs[c].imshow(fre[c, 0])
            axs[c].axis('off')  # 关闭坐标轴
        else:
            for r in range(row):
                axs[c, r].imshow(fre[row * c + r, 0])
                axs[c, r].axis('off')  # 关闭坐标轴
    fig.suptitle(title, fontsize=25, y=0.95)  # y参数调整标题垂直位置
    if save == True:
        plt.savefig(save_path, bbox_inches='tight')
    else:
        plt.show()


# 示例用法
def random_augment_to_B(tensor: torch.Tensor, B: int) -> torch.Tensor:
    """
    将输入张量从 [b,c,h,w] 扩充到 [B,c,h,w]
    - 若 b >= B：直接返回原始数据
    - 若 b < B：随机采样（允许重复）后拼接，并打乱顺序
    """
    b, c, h, w = tensor.shape
    if b >= B:
        return tensor

    # 随机采样补充样本
    n = B - b
    indices = torch.randint(low=0, high=b, size=(B,))  # 允许重复的随机索引
    supplement = tensor[indices]

    # 合并原始数据与补充数据
    # combined = torch.cat([tensor, supplement], dim=0)
    #
    # # 打乱所有样本的顺序
    # shuffled_indices = torch.randperm(B)
    return supplement  # combined[shuffled_indices]


def calculate_psnr(img1, img2, edge=False, edge_idx=0):
    """
    计算两个图像之间的峰值信噪比（PSNR）。

    参数：
        img1 (torch.Tensor): 第一个图像，形状为 (batch_size, channels, height, width)。
        img2 (torch.Tensor): 第二个图像，形状为 (batch_size, channels, height, width)。

    返回：
        float: PSNR值。
    """
    if edge == False:
        mse = F.mse_loss(img1, img2)
        if mse == 0:
            return float('inf')
        max_pixel = 1
        psnr = 20 * torch.log10(max_pixel / torch.sqrt(mse))
    else:
        mask = torch.ones(img1.shape).cuda()
        pix_num = img1.shape[-1] ** 2 - (img1.shape[-1] - 2 * edge_idx) ** 2
        mask[:, :, edge_idx:-edge_idx, edge_idx:-edge_idx] = 0
        mask = mask.to(torch.bool)

        mse = F.mse_loss(img1[mask], img2[mask])
        if mse == 0:
            return float('inf')
        max_pixel = 1
        psnr = 20 * torch.log10(max_pixel / torch.sqrt(mse))
    return np.round(psnr.item(), 3)


def random_rotate(tensor, min_angle, max_angle):
    """
    Rotates a given tensor by a random angle within the specified range.

    Args:
        tensor (torch.Tensor): The input tensor of shape [b, c, k, k].
        min_angle (float): The minimum rotation angle in degrees.
        max_angle (float): The maximum rotation angle in degrees.

    Returns:
        torch.Tensor: The rotated tensor.
    """
    # Ensure the input tensor is of shape [b, c, k, k]
    assert tensor.dim() == 4, "Input tensor must be of shape [b, c, k, k]"

    # Generate a random angle between min_angle and max_angle
    angle = random.uniform(min_angle, max_angle)

    # Rotate each image in the batch individually
    rotated_tensors = []
    for i in range(tensor.size(0)):
        rotated_image = TF.rotate(tensor[i], angle)
        rotated_tensors.append(rotated_image)

    # Stack the rotated images back into a single tensor
    rotated_tensor = torch.stack(rotated_tensors)

    return rotated_tensor


def grad_mean_clamp(grad, scopr):
    mean_grad = grad.abs().mean(dim=0, keepdim=True)  # .repeat(grad.shape[0],1,1)
    portion = (grad.abs() / scopr).mean(dim=0, keepdim=True)
    portion1 = (grad.abs() / scopr)
    # coff = 0.1 * scopr /mean_grad
    # print(np.round(mean_grad[0,2,:9].data.cpu().numpy()),2)
    print(np.round(portion[0, 2, :8].data.cpu().numpy(), 2))
    # print(np.round(portion1[:,2,0].data.cpu().numpy(),2))

    # grad = torch.clamp(grad,3 * mean_grad,-3*mean_grad)
    # grad = torch.where(grad.abs()<0.001 * mean_grad,grad  *  0.001*mean_grad/grad.abs(),grad)
    return grad


def step_max_clamp(grad, step_max, scopr):
    grad = torch.where(grad > step_max * scopr, step_max * scopr, grad)
    grad = torch.where(grad < -step_max * scopr, -step_max * scopr, grad)
    grad = torch.where(torch.isnan(grad), 0., grad)
    return grad


def regenerate_opd_by_zernike(opd, cart, p_err=False):
    f, c, sample_delta, _ = opd.shape
    coff = cart.fit_cart_grid(opd.reshape(-1, sample_delta, sample_delta))
    coff = coff.reshape(f, c, -1)
    coff[:, :, :1] = 0
    opd_recons = zernike2psf_sensor(coff, cart, half_apture_max, sample_per_fov_psf, sample_delta,
                                    opd_chazhi_times,
                                    PSF_scale, n_PSF_sensor_pixel, PSF_sample_scale, inter_opd_mask, target_efl,
                                    wave_sys,
                                    wave_num=wave_num, return_opd=True)
    pvt_opd = (torch.max(opd[:, :, cart.valid_mask], dim=-1).values - torch.min(opd[:, :, cart.valid_mask],
                                                                                dim=-1).values)
    pvt_opd_re = (torch.max(opd_recons[:, :, cart.valid_mask], dim=-1).values - torch.min(
        opd_recons[:, :, cart.valid_mask], dim=-1).values)

    if p_err == True:
        print('recons err: ', (pvt_opd_re - pvt_opd).abs().mean())
    return opd_recons




def psf2opd(MLP_init,kernal_target, zernike_ideal, weight_diff=10, weight_sensi_max=1,
                                num_iterations=100, learning_rate=0.01, zernike_target=None):

    _, _, K, _ = kernel_ideal.shape
    # 使用理想系统优化出来的MLP作为起点，将MLP的参数作为待优化参数

    optimizer_k = torch.optim.Adam(MLP_init.parameters(), lr=learning_rate * 1)#,betas = (0.7, 0.8))
    optimizer_k.zero_grad()
    # scheduler_k = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer_k, T_0=lr_adj, eta_min=0)
    scheduler_k = torch.optim.lr_scheduler.StepLR(optimizer_k, step_size=(num_iterations//4)//20, gamma=0.8)

    # 使用课程学习，一开始只预测中间一半的视场
    init_num = 3
    op_mask = squr_mask(opd.shape[0], init_num)
    op_center_mask = squr_mask(opd.shape[0], -2)


    for iteration in range(num_iterations):
        if (iteration+1)%(num_iterations//4)==0:
            optimizer_k = torch.optim.Adam(MLP_init.parameters(), lr=learning_rate * 1)
            scheduler_k = torch.optim.lr_scheduler.StepLR(optimizer_k, step_size=(num_iterations//4) // 20, gamma=0.8)

            op_center_mask = squr_mask(opd.shape[0], init_num)
            init_num = init_num+1
            op_mask = squr_mask(opd.shape[0], init_num)


        start = time.time()
        zernike_real = MLP_init(field_idx)[0]
        kernel_real = zernike2psf_sensor(zernike_real[op_mask], cart, half_apture_max, sample_per_fov_psf, sample_delta,
                                         opd_chazhi_times, PSF_scale, n_PSF_sensor_pixel, PSF_sample_scale,
                                         inter_opd_mask, target_efl, wave_sys,
                                         wave_num=wave_num, return_opd=False,light_noise = light_noise,center_replace=center_replace)
        # Calculate losses for estimated image
        # loss_kernal = weight_diff * F.mse_loss(kernel_real.sum(dim=-1), kernal_target[op_mask].sum(dim=-1)) \
        #               + F.mse_loss(kernel_real.sum(dim=-2), kernal_target[op_mask].sum(dim=-2))

        loss_kernal =  F.mse_loss(kernel_real, kernal_target[op_mask]) #+ F.mse_loss(kernel_real, kernal_target[op_mask])

        # 让模糊预测的图像原本的模糊图像相似，以更新预测的图像

        grad1 = torch.autograd.grad(
            loss_kernal, MLP_init.parameters(),
            retain_graph=True,  # 保留计算图[5](@ref)
            create_graph=False
        )
        grad_norm1 = torch.norm(torch.cat([g.view(-1) for g in grad1]), p=2)


        loss_sensitive, loss_show = Zernike_loss.cal_zernike_loss(zernike_real, 1, 0,weight_tv_extra=0.00000, )
        # loss_zernike = weight_sensi_max * loss_sensitive

        # zernike项正则化损失
        grad2 = torch.autograd.grad(
            loss_sensitive, MLP_init.parameters(),
            retain_graph=True,  # 保留计算图[5](@ref)
            create_graph=False
        )
        grad_norm2 = torch.norm(torch.cat([g.view(-1) for g in grad2]), p=2)

        # # 还有一个课程学习，利用低视场的已知量
        # loss_curr = F.mse_loss(zernike_real[op_center_mask,:,:] ,zernike_target[op_center_mask][op_center_mask, :, :])

        # # zernike项正则化损失
        # grad3 = torch.autograd.grad(
        #     loss_curr, MLP_init.parameters(),
        #     retain_graph=True,  # 保留计算图[5](@ref)
        #     create_graph=False
        # )
        # grad_norm3 = torch.norm(torch.cat([g.view(-1) for g in grad3]), p=2)


        # 5. 动态权重计算
        weight1 = 1*(0.1**(1/num_iterations))**iteration / (grad_norm1.detach() + 1e-8)  # 分离计算图[1](@ref)
        weight2 = 1.0 / (grad_norm2.detach() + 1e-8)
        # weight3 = 1.0/(grad_norm3.detach() + 1e-8)


        for p_num in range(len(optimizer_k.param_groups[0]['params'])):
            optimizer_k.param_groups[0]['params'][p_num].grad =weight1 *  grad1[p_num] + weight2  * grad2[p_num] *weight_sensi_max #+ weight3* grad3[p_num]
                                                               #+ 0.5 * 1 *weight2 * 2* loss_sensitive *grad2[p_num]

        # weight_sensi_max,lambda_vec,mu= update_augmented_lagrangian_weights(None, loss_sensitive,lambda_vec, mu, iteration,
        #                                                                     num_iterations,mu_max=1e4, mu_min=1e-3,constraint_tol=2,lambda_clamp=1e6)
        # # 6. 组合总损失
        # total_loss = weight1 * loss_kernal + weight2 * loss_sensitive * weight_sensi_max
        #
        # # print(weight1,weight2)
        #
        # (total_loss).backward()

        optimizer_k.step()
        optimizer_k.zero_grad()

        scheduler_k.step()

        end = time.time()
        if (iteration+1) % (num_iterations//5)== 0:
            print(
                f"Iteration {iteration}: loss_kernal={loss_kernal.item()}, Loss sensi={loss_show}  "
                f"  kernel psnr={calculate_psnr(kernel_real.data, kernal_target[op_mask])}",
                f"zernike psnr={calculate_psnr(zernike_real[:, :, 1:].data, zernike_target[:, :, 1:])}",
                f"time={np.round(end - start, 4)}",
            )

        if (iteration+1) % (num_iterations//5) == 0:
            print(iteration)
            zernike_real.data[:, :, 0] = 0.
            opd_pre = zernike2psf_sensor(zernike_real.data, cart, half_apture_max, sample_per_fov_psf, sample_delta,
                                         opd_chazhi_times,
                                         PSF_scale, n_PSF_sensor_pixel, PSF_sample_scale, inter_opd_mask, target_efl,
                                         wave_sys,
                                         wave_num=wave_num, return_opd=True,center_replace=center_replace)
            opd_pre = opd_noz3 + (opd_pre - opd)
            opd_pre[:, :, cart.valid_mask] = opd_pre[:, :, cart.valid_mask] - opd_pre[:, :, cart.valid_mask].mean(dim=-1,keepdim=True)

            for wave_i in range(wave_max - wave_min):
                max_err = (
                    (opd_n_no_z3[:, wave_i][:, cart.valid_mask] - opd_pre[:, wave_i][:, cart.valid_mask]).abs().max(
                        dim=-1).values).max(dim=0).values
                pes = pearson_correlation_4d(opd_pre[:, wave_i, cart.valid_mask],
                                             opd_n_no_z3[:, wave_i, cart.valid_mask])
                mean_err = (opd_n_no_z3[:, wave_i][:, cart.valid_mask] - opd_pre[:, wave_i][:,
                                                                         cart.valid_mask]).abs().mean()
                # piexun_list[i, wave_i] = pes.mean()
                # maxerr_lsit[i, wave_i] = max_err
                # mean_err_list[i, wave_i] = mean_err
                print('wave ' + str(wave_i) + ': ', 'opd ', mean_err, 'max err ', max_err, 'pes ', pes.mean().item())
            # if iteration>1000 and mean_err>0.1:
            #     print('lr err--------------------------------------------------')
            #     break
        # zernike_real.data[:,:,0] = coff_noise.data[:,:,0]

        # if iteration % 100 == 0:
        #
        #     plot3(image_blur, estimated_image, image_blur[2:3], estimated_image[2:3], save=True,
        #           path='../fig/predict' + str(cuda_num) + '/' + str(i) + '_', i=iteration)

    # show_psf_fft(kernel_real[:, 0:1], squr=True, save=True,
    #              save_path=folder_path+'/'+psf_path_name+'_'+str(i)+'_'+str(learning_rate)+'_lsf2_'+str(weight_sensi_max)+'.png'
    #              ,title=np.round((kernel_real.data- kernal_target).abs().mean().item(),6))
    return (kernel_real.data- kernal_target).abs().mean().detach(), mean_err.detach(),zernike_real.detach()



def save2dnp2png(img, path):
    img = img.data.cpu().numpy().astype(np.uint8)  # 确保数据类型为uint8

    # 将Numpy数组转换为PIL图像对象
    img = Image.fromarray(img)

    # 保存图像
    img.save(path)


def psf2sensor(psf, sample=7):
    sum_pooling = nn.AvgPool2d((sample, sample), sample)
    # 使用卷积操作进行求和
    psf = (sum_pooling(psf) * (sample ** 2))
    return psf




# 示例使用
# B = 模糊图像，K_ideal = 理想PSF
# estimated_psf = estimate_psf(B, K_ideal, lambda_reg=0.1, alpha=0.01, max_iter=100)
if __name__ == "__main__":
    # 清晰图像
    IMG_PATH = '../fig/dataset/toy_init.png'
    image_size = 96
    image_num = 50
    image_times = 10


    times = 50


    N = 40

    radial_order = 6
    # 前置准备参数
    scale =1
    half_apture_max = ( 9/ 2) * scale # 130
    half_apture_min = ( 0/ 2) *scale # 29.43
    target_efl = 50*scale# 502.954
    sample_delta = 35
    surf_num = 6
    # sensor_pixel_list = [0.002,0.005,0.008]
    sensor_pixel_list = [0.005]

    for s_i in range(len(sensor_pixel_list)):
        sensor_pixel = sensor_pixel_list[s_i]
        center_replace = 0#sensor_pixel/4
        PSF_scale = 0.0349
        fre_psf_min = 0.0003  # 0.0003
        # wave_sys = torch.tensor([[0.6563, 0.58756, 0.4861]]).unsqueeze(-1).unsqueeze(-1).cuda()
        wave_sys = torch.tensor([[ 0.58756]]).unsqueeze(-1).unsqueeze(-1).cuda()

        wave_sys = wave_sys / 1000
        # psf_r = process_opd('psf/psf_n_f_s0.mat', flip=False)

        n_PSF_sensor_pixel, D_for_PSF, PSF_sample_scale, sample_per_fov_psf, opd_chazhi_times \
            = PSF_para_init(half_apture_max, target_efl, sample_delta, sensor_pixel, PSF_scale=PSF_scale,
                            fre_psf_min=fre_psf_min, wave_sys=wave_sys, chazhi_num=1)

        # opd_chazhi_times=1
        # 生成归一化网格坐标（假设相位数据在单位圆内）
        x = torch.linspace(-1, 1, sample_delta).cuda()
        y = torch.linspace(-1, 1, sample_delta).cuda()
        xv, yv = torch.meshgrid(x, y)


        inter_opd_mask = maks_2D(sample_delta * opd_chazhi_times)

        # exp_list = ['Q1_dxyt','Q2_dxyt','Q3_dxyt','Q1_all','Q2_all','Q3_all']
        exp_list = ['Q2_dxyt','Q2_all']
        # exp_list = ['Q2_dxyt']
        # noise_list = [0.03]
        noise_list = [0.001] #

        for n_i in range(len(noise_list)):
            for exp in range(len(exp_list)):
                print(exp_list[exp])
                # 数据路径
                main_path = '../data/'
                psf_path_noz3_name = 'cooke_02_' + exp_list[exp] #dg_desen_ #cooke_02_ #DG_efl5F25PV01DE008T3
                psf_path_name = 'cooke_02_' + exp_list[exp]#+'_d02' # dg_desen_#cooke_02_#dg_15_
                psf_path_noz3 = main_path + psf_path_noz3_name + '/'
                psf_path = main_path + psf_path_name + '/'
                noise_level = noise_list[n_i]

                # 选取波长，wave_num第几个，从wave_min到wave_max
                wave_num = 0
                wave_min = 0
                wave_max = 1
                # 有额外离焦的理想光程差
                opd, opd_valid_mask = process_opd(psf_path + 'opd_n_f0.mat', return_mask=True)
                opd = opd.cuda()  # [:, wave_min:wave_max]
                opd_valid_mask = opd_valid_mask.cuda()

                # 初始化Zernike多项式
                cart = RZern(radial_order, epsilon=half_apture_min / half_apture_max,
                                    device='cuda:' + str(cuda_num),valid_mask= opd_valid_mask[opd.shape[0] // 2, 0])

                cart.make_cart_grid(xv, yv)

                # cart.valid_mask =


                op_mask = squr_mask(opd.shape[0], 6)
                op_center_mask = squr_mask(op_mask.sum().item(), -2)
                opd = opd[op_mask]
                f, c, _, _ = opd.shape
                light_noise =0#Z3_phase(sample_delta,size=1,num_same=7,noise_l = 0.0)# Z3_phase(sample_delta,size=2)#Z3_phase2(sample_delta,size=2,num_same=7)#rand_phase(cart)
                opd[:,:,cart.valid_mask] = opd[:,:,cart.valid_mask] - opd[:,:,cart.valid_mask].mean(dim=-1,keepdim=True)

                coff_ideal = (cart.fit_cart_grid(opd.reshape(-1, sample_delta, sample_delta))).reshape(f, c, -1)
                rho = inscribed_circle_polar(sample_delta ** 2,squr=True)
                rho[:,:,0] = torch.where(cart.valid_mask==False,np.nan,rho[:,:,0])
                rho[:,:,1] = torch.where(cart.valid_mask==False,np.nan,rho[:,:,1])

                H = inscribed_circle_polar(opd.shape[0], squr=True)


                # 无额外离焦的理想光程差
                opd_noz3 = process_opd(psf_path_noz3 + 'opd_n_f0.mat').cuda()[:, wave_min:wave_max][op_mask]

                opd_noz3[:,:,cart.valid_mask] = opd_noz3[:,:,cart.valid_mask] - opd_noz3[:,:,cart.valid_mask].mean(dim=-1,keepdim=True)

                Zernike_loss = zernike_loss(opd_path=psf_path + 'opd_n_f', cart=cart, N=300, op_mask=op_mask, wave_min=wave_min,
                                            wave_max=wave_max,light_noise=0)
                # 视场归一化索引
                field_idx = inscribed_circle_polar(opd_noz3.shape[0],squr=True)
                field_idx = field_idx.flatten(0,1).unsqueeze(0)

                # 使用MLP建立视场和系数之间的关系
                zernike_mlp = ZernikeMLP(opd.shape[1],coff_ideal.shape[-1]).cuda()
                #
                #
                zernike_mlp = train_mlp_with_multi_opd(zernike_mlp, Zernike_loss.cofflist[:1],field_idx,epoch=2000)

                # plot_coff_fig(Zernike_loss.cofflist)
                # 加载理想光程差，并计算理想psf作为起点
                kernel_ideal = zernike2psf_sensor(coff_ideal, cart, half_apture_max, sample_per_fov_psf, sample_delta,
                                                  opd_chazhi_times, PSF_scale, n_PSF_sensor_pixel, PSF_sample_scale, inter_opd_mask,
                                                  target_efl, wave_sys,
                                                  wave_num=wave_num, return_opd=False,center_replace=center_replace)

                mean_err_list = np.zeros((1,times, wave_max - wave_min))
                zer_pre_list =  np.zeros((1,times, opd.shape[0],wave_max - wave_min,coff_ideal.shape[-1]))

                mean_err_list_model = np.zeros((1,times, wave_max - wave_min))
                zer_pre_list_model =  np.zeros((1,times, opd.shape[0],wave_max - wave_min,coff_ideal.shape[-1]))
                folder_path = '../result/fig/' + psf_path_name
                if not os.path.exists(folder_path):
                    os.makedirs(folder_path)  # 自动递归创建多级目录
                    print(f"文件夹 '{folder_path}' 已创建")
                else:
                    print(f"文件夹 '{folder_path}' 已存在")
                time_list = np.zeros(times)
                w_list = []
                delta_list = []
                for i in range(times):
                    i = i
                    start_i =time.time()
                    print(i, '----------------------------------------------------------------------')
                    # 有额外离焦情况下的光程差
                    opd_n = process_opd(psf_path + 'opd_n_f' + str(0 + i) + '.mat').cuda()[:, wave_min:wave_max][op_mask]
                    opd_n[:, :, cart.valid_mask] = opd_n[:, :, cart.valid_mask] - opd_n[:, :, cart.valid_mask].mean(dim=-1,keepdim=True)

                    # opd_n = regenerate_opd_by_zernike(opd_n, cart, p_err=True)
                    # 无额外离焦情况下的光程差
                    opd_n_no_z3 = process_opd(psf_path_noz3 + 'opd_n_f' + str(0 + i) + '.mat').cuda()[:, wave_min:wave_max][
                        op_mask]
                    opd_n_no_z3[:, :, cart.valid_mask] = opd_n_no_z3[:, :, cart.valid_mask] - opd_n_no_z3[:, :, cart.valid_mask].mean(dim=-1,keepdim=True)

                    # opd_n_no_z3 = regenerate_opd_by_zernike(opd_n_no_z3, cart, p_err=True)
                    # opd_n  = opd_n - opd_noz3[:,:,sample_delta//2:sample_delta//2+1,sample_delta//2:sample_delta//2+1]


                    print('离焦对准：',((opd_n_no_z3 - opd_noz3) - (opd_n - opd))[:,:,cart.valid_mask].abs().mean())
                    coff_noise_no_z3 = cart.fit_cart_grid(opd_n_no_z3.reshape(-1, sample_delta, sample_delta))
                    coff_noise_no_z3 = coff_noise_no_z3.reshape(f, c, -1)

                    coff_noise = cart.fit_cart_grid(opd_n.reshape(-1, sample_delta, sample_delta))
                    coff_noise = coff_noise.reshape(f, c, -1)


                    kernel_noise = opd2psf_sensor(opd_n+light_noise, cart, half_apture_max, sample_per_fov_psf, sample_delta,
                                                      opd_chazhi_times,
                                                      PSF_scale, n_PSF_sensor_pixel, PSF_sample_scale, inter_opd_mask, target_efl,
                                                      wave_sys,
                                                      wave_num=wave_num, return_opd=False,center_replace = center_replace)

                    # show_psf_fft(kernel_noise[:, 0:1], squr=True, save=True,
                    #              save_path=folder_path + '/' + psf_path_name +'_' +str(i)+ '_target.png')


                    opd_noise = zernike2psf_sensor(coff_noise, cart, half_apture_max, sample_per_fov_psf, sample_delta,
                                                   opd_chazhi_times,
                                                   PSF_scale, n_PSF_sensor_pixel, PSF_sample_scale, inter_opd_mask, target_efl,
                                                   wave_sys,
                                                   wave_num=wave_num, return_opd=True,center_replace = center_replace)

                    # pvt = (torch.max(opd_noise.reshape(49, 3, -1), dim=-1).values - torch.min(opd.reshape(49, 3, -1),
                    #                                                                     dim=-1).values).data.cpu().numpy()

                    print((opd_n_no_z3[:, :, cart.valid_mask] - opd_noz3[:, :, cart.valid_mask]).abs().mean())

                    # kernel_noise = zernike2psf_sensor_by_FC(coff_noise, model1, model2, model3)

                    kernel_noise = add_gaussian_noise(kernel_noise, noise_level, 10)
                    kernel_noise = F.relu(kernel_noise)
                    kernel_noise = kernel_noise / kernel_noise.sum(dim=(-2, -1), keepdim=True)
                    weight_sensi_max = 1
                    epoch = 1000

                    # kernel_noise = kernel_noise*0
                    # kernel_noise[:,:,3,3]=1

                    print(0.0001,'----------------------------------------------------------------')



                    _, mean_err1,zernike_pre1 = psf2opd(copy.deepcopy(zernike_mlp),kernel_noise, coff_ideal, weight_diff=0.01,
                                                                                  weight_sensi_max=weight_sensi_max,
                                                                                  num_iterations=epoch,
                                                                                  learning_rate=0.001, zernike_target=coff_noise)


                #     w_list.append(W1.unsqueeze(0))
                #     delta_list.append(delta1.unsqueeze(0))
                #     mean_err_list_model[0,i] = mean_err_model.item()
                #
                #
                # # savemat('../result/'+psf_path_name+'_'+str(weight_sensi_max)+'e'+str(epoch)+'n'+str(noise_level)+'s'+str(sensor_pixel)+'_model.mat',{'mean_err':mean_err_list
                # #                                                                                                                                ,'zer_pre':zer_pre_list})
                # # savemat('../result/'+psf_path_name+'_model'+str(weight_sensi_max)+'e'+str(epoch)+'n'+str(noise_level)+'s'+str(sensor_pixel)+'_model.mat',{'mean_err':mean_err_list_model
                # #                                                                                                                                ,'zer_pre':zer_pre_list_model})
                # savemat('../result/'+psf_path_name+'_model'+'e'+str(epoch)+'n'+str(noise_level)+'s'+str(sensor_pixel)+'_55_model.mat',{'W': torch.cat(w_list, dim=0).data.cpu().numpy()
                #             , 'delta': torch.cat(delta_list, dim=0).data.cpu().numpy(),'mean_err':mean_err_list_model})






