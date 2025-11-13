import scipy.io
import torch
import math
from  plot_fun import *
import torch.nn as nn
torch.set_default_dtype(torch.float64)
import torch.nn.functional as F
import matplotlib.pyplot as plt
import random
from torch import optim

class MappingModel(nn.Module):
    def __init__(self):
        super(MappingModel, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(36, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 49)
        )

    def forward(self, x):
        return self.main(x)

def nanstd_pytorch(tensor, dim=None, unbiased=True):
    # 创建掩码过滤 NaN 值
    mask = ~torch.isnan(tensor)
    valid_data = tensor[mask]

    # 计算标准差（unbiased=True 对应样本标准差，False 对应总体标准差）
    if valid_data.numel() == 0:
        return torch.tensor(torch.nan)  # 全为 NaN 时返回 NaN
    return torch.std(valid_data, dim=dim, unbiased=unbiased)


def pearson_correlation_4d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    计算两个四维张量在后两维（h,w）上的皮尔逊相关系数
    输入：
        x: shape [b, c, h, w]
        y: shape [b, c, h, w]
    输出：
        corr_matrix: shape [b, c] 相关系数矩阵
    """
    # 展平后两维
    # x_flat = x.view(*x.shape[:-2], -1)  # [b, c, h*w]
    # y_flat = y.view(*y.shape[:-2], -1)  # [b, c, h*w]

    # 计算均值
    x_mean = torch.mean(x, dim=-1, keepdim=True)
    y_mean = torch.mean(y, dim=-1, keepdim=True)

    # 中心化
    x_centered = x - x_mean
    y_centered = y - y_mean

    # 计算协方差和标准差
    cov = torch.sum(x_centered * y_centered, dim=-1)
    x_std = torch.sqrt(torch.sum(x_centered ** 2, dim = -1))
    y_std = torch.sqrt(torch.sum(y_centered ** 2, dim = -1))

    # 计算相关系数（添加eps防止除以零）
    eps = 1e-8
    corr = cov / (x_std * y_std + eps)

    return corr

def show_psf_fft(PSF_imaging, squr=False, showfre=False, save=False, save_path=None):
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
    if save == True:
        plt.savefig(save_path)
    else:
        plt.show()


def process_opd(file_path,opd_chazhi_times=1,valid_mask=None,flip=True,nan_save = False,return_mask=False):
    # 读取 .mat 文件
    mat_data = scipy.io.loadmat(file_path)
    opd = torch.from_numpy(mat_data['tensor']).cuda()  # 假设变量名为 'opd'，需根据实际调整
    opd = opd[0]
    sample = opd.shape[-1] * opd_chazhi_times
    if opd.shape[-1]%2==0:
        opd = F.pad(opd, pad=(0, 1, 0, 1), mode='constant', value=float('nan'))
    if flip == True:
        opd = torch.flip(opd, dims=[1])
    mask = (torch.isnan(opd) | torch.isinf(opd))
    if nan_save==False:
        if mask.sum() > 0:
            opd[mask] = 0
    # 验证每个视场的mask是一样的：
    # for i in range(mask.shape[0]):
    #     err_num = (mask[i,0] != mask[mask.shape[0]//2,0]).sum()
    #     print(i,':',err_num)
    # opd = F.interpolate(opd,(sample,sample),mode='bicubic',align_corners=True)
    # opd = F.interpolate(opd,(sample,sample),mode='nearest')

    # opd = torch.where(valid_mask,opd,0.)
    if return_mask:
        return opd,~mask
    else:
        return opd

def add_gaussian_noise(images, noise_level=3.,times=1):
    """
    给输入的图片张量添加高斯噪声。

    参数:
    images (torch.Tensor): 形状为 [b, c, h, w] 的图片张量。
    noise_level (float): 噪声的标准差。

    返回:
    torch.Tensor: 添加了高斯噪声的图片张量。
    """
    # 确保输入是浮点型张量
    if not images.dtype == torch.float32 and not images.dtype == torch.float64:
        images = images.float()

    # 生成与输入张量相同形状的高斯噪声
    noise = 0
    for i in range(times):
        noise_i = torch.randn_like(images) * noise_level
        noise += noise_i/times
    # 将噪声添加到原始图像上
    noisy_images = images + noise

    return noisy_images


def batch_zernike_fit(data, cart):
    """
    批量Zernike拟合四维光程差数据

    参数:
        data: numpy数组，形状为[field_num, c, h, w]的相位数据
        radial_order: Zernike多项式最大径向阶数（默认7对应前36项）

    返回:
        coefficients: Zernike系数矩阵[field_num, c, n_coeffs]
        errors: 拟合误差矩阵[field_num, c]（RMS误差）
    """
    field_num, c_num, h, w = data.shape

    n_coeffs = cart.nk  # 获取系数总数
    # 预分配存储空间
    # 遍历所有视场和波长
    data = data.contiguous().view(field_num * c_num, h, w)
    # 获取当前相位数据

    # 执行Zernike拟合
    coeff = cart.fit_cart_grid(data)

    # 重建波前并计算残差
    phase_recon = cart.eval_grid(coeff, matrix=True)
    residual = (data - phase_recon)[:,cart.valid_mask]

    errors = residual.abs().mean()#nanstd_pytorch(residual)
    coeff = coeff.contiguous().view(field_num, c_num, n_coeffs)
    return coeff, errors



def cal_grad(image):
    """
    计算图像的TV损失（Total Variation Loss）。

    参数:
    image (torch.Tensor): 输入图像张量，形状为 [b, c, h, w]。

    返回:
    torch.Tensor: TV损失值。
    """
    # 计算水平方向和垂直方向的梯度
    dx = torch.diff(image, dim=-1)  # 宽度方向的差分
    dy = torch.diff(image, dim=-2)  # 高度方向的差分

    return dx, dy

def boundary_loss(tensor: torch.Tensor,
                  max_range: torch.Tensor,
                  min_range: torch.Tensor) -> torch.Tensor:
    """
    计算边界损失函数：
    - 当tensor > max_range时，损失为 (tensor - max_range)
    - 当tensor < min_range时，损失为 (min_range - tensor)
    - 边界内数值不产生损失

    参数：
    tensor: 输入张量，形状为 [b, ...]（任意维度）
    max_range: 最大边界值，形状为 [b]
    min_range: 最小边界值，形状为 [b]

    返回：
    loss: 标量损失值
    """
    # 扩展维度以匹配输入张量的形状（例如：[b, 1, 1] 用于3D张量）
    # max_expanded = max_range.view(-1, *([1] * (tensor.dim() - 1)))
    # min_expanded = min_range.view(-1, *([1] * (tensor.dim() - 1)))

    # 计算越界部分损失（使用ReLU实现条件判断）
    upper_loss = F.relu(tensor - max_range)  # 上边界越界损失
    lower_loss = F.relu(min_range - tensor)  # 下边界越界损失

    # 合并损失并取均值（也可改为.sum()）
    total_loss = (upper_loss + lower_loss).sum()
    return total_loss

def PSF_para_init(half_apture_max=(40 / 2 * 0.05), target_efl=5, sample_delta=35, sensor_pixel=0.005, PSF_scale=0.034,
                  fre_psf_min=0.0003, wave_sys=torch.tensor([[0.6563, 0.58756, 0.4861]]).cuda(),chazhi_num=None):


    fre_max  = (sample_delta-1)/2 *  torch.min(wave_sys) * target_efl / 2 / half_apture_max/2
    opd_chazhi_times = ((PSF_scale/2)//fre_max)+1
    if opd_chazhi_times%2==0:
        opd_chazhi_times =opd_chazhi_times+1
    if chazhi_num!=None:
        opd_chazhi_times = 1

    n_PSF_sensor_pixel = math.ceil(PSF_scale / sensor_pixel)
    if n_PSF_sensor_pixel % 2 == 0:
        n_PSF_sensor_pixel = n_PSF_sensor_pixel + 1
    # 频率最大值(探测器尺寸，要求PSF的最大直径的一半) = 1/2 * sample_delta *λ* F#, 点之间频率间隔delta = λ* F
    # sample_delta_min =PSF_max*2*D/ λ_min/f
    # 对于一定尺寸的PSF限制，sample_delta并不需要太高。

    # 如果想要频率间隔为θ，需要光阑最小尺寸为 D = λ*f/θ，f=50 θ=0.001，对应D=34.2

    D_for_PSF = torch.max(wave_sys) * target_efl / fre_psf_min/2
    PSF_sample_scale = torch.ceil(
        D_for_PSF*opd_chazhi_times / (half_apture_max * 2) * (sample_delta - 1)) + 1  # 达到指定最小频率精度所需要的P做FFT前的大小
    PSF_sample_scale = int(PSF_sample_scale.item())
    if PSF_sample_scale % 2 == 0:
        PSF_sample_scale = PSF_sample_scale + 1
    # 计算该膨胀D下，最小波长对应最小频率间隔是多少，然后预估会裁下多大的PSF点数，然后规定一个插值数量，两倍于该数字，使得差值合理一些
    theta_min_lamda = torch.min(wave_sys) * target_efl / D_for_PSF/2
    sample_max_lamda_min = torch.ceil(PSF_scale / theta_min_lamda) + 2
    sample_per_fov_psf = int(torch.ceil(1 * sample_max_lamda_min / n_PSF_sensor_pixel))
    return n_PSF_sensor_pixel, D_for_PSF, PSF_sample_scale, sample_per_fov_psf,int(opd_chazhi_times)



def pad_or_interpolate_tensor(tensor, target_height, target_width, inter=False):
    """
    Pads or interpolates the last two dimensions (height and width) of a 4D tensor to the specified target height and width.
    Zero-padding is added to the bottom and right sides if inter=False. If inter=True, the tensor is interpolated.

    Args:
        tensor (torch.Tensor): The input tensor with shape [b, c, h, w].
        target_height (int): The target height after processing.
        target_width (int): The target width after processing.
        inter (bool): If True, interpolate the tensor; otherwise, pad the tensor.

    Returns:
        torch.Tensor: The processed tensor with shape [b, c, target_height, target_width].
    """
    current_height = tensor.size(2)
    current_width = tensor.size(3)

    if inter:
        # Interpolate the tensor to the target size
        processed_tensor = F.interpolate(tensor, size=(target_height, target_width), mode='bilinear',
                                         align_corners=False)
    else:
        # Calculate the padding needed for each dimension
        pad_height = max(target_height - current_height, 0)
        pad_width = max(target_width - current_width, 0)

        # Padding amounts for bottom and right sides
        pad_bottom = pad_height
        pad_right = pad_width

        # Apply padding
        processed_tensor = F.pad(tensor, (0, pad_right, 0, pad_bottom), mode='constant', value=0)

    return processed_tensor


def shift_tensor(tensor, shift):
    # 获取张量的形状
    b, c, h, w = tensor.shape

    # 创建一个新的全零张量
    new_tensor1 = torch.zeros_like(tensor).cuda()

    new_tensor2 = torch.zeros_like(tensor).cuda()
    new_tensor3 = torch.zeros_like(tensor).cuda()
    new_tensor4 = torch.zeros_like(tensor).cuda()

    # 计算实际的平移量，确保不超过通道数
    # actual_shift = min(shift, h)
    # 将原张量的前部分复制到新张量的后部分
    new_tensor1[:, :, :h-shift, :] = tensor[:, :, shift:, :]
    new_tensor2[:, :, h-shift:, :] = tensor[:, :, :shift, :]
    new_tensor3[:, :, :, :w-shift] = tensor[:, :, :, shift:]
    new_tensor4[:, :, :, w-shift:] = tensor[:, :, :, :shift]

    new_tensor = torch.cat((new_tensor1,new_tensor2,new_tensor3,new_tensor4),dim=1)
    return new_tensor


def compute_PR(opd, PSF_sample_scale,valid_mask = None):
    pad_times = 10
    # inten_2d = torch.zeros(opd.shape).cuda()
    # mask = (torch.isnan(opd) | torch.isinf(opd))
    if valid_mask!=None:
        mask = valid_mask

    sample_opd = opd.shape[-1]
    # opd = F.interpolate(opd,(sample_opd*opd_chazhi_times,sample_opd*opd_chazhi_times))

    inten_2d = torch.where(mask, 1, 0)
    if PSF_sample_scale>opd.shape[-1]:
        padding = (0, PSF_sample_scale - opd.shape[-1], 0, PSF_sample_scale - opd.shape[-1])
        opd = F.pad(opd, padding, "constant", 0)
        inten_2d = F.pad(inten_2d, padding, "constant", 0)
    # opd = pad_or_interpolate_tensor(opd,pad_times*opd.shape[-1],pad_times*opd.shape[-1],inter=True)

    P = inten_2d * torch.exp(1j * opd * 2 * torch.pi)

    # 对最后两个维度 (h, w) 做 FFT
    fft_P = torch.fft.fft2(P, dim=(-2, -1))  # 仅在 h 和 w 维度做 FFT

    # 计算 FPR（频域功率谱）
    FPR = fft_P * torch.conj(fft_P)  # 点乘共轭

    PSF = torch.abs(torch.fft.fftshift(torch.fft.fftshift(FPR, dim=-1), dim=-2)) ** 2
    # 找到最大值并归一化
    max1 = torch.max(torch.max((PSF), dim=-1, keepdim=True).values, dim=-2, keepdim=True).values
    # sum1 =  (torch.sum( torch.sum(PSF,dim=-1),dim=-1).unsqueeze(-1).unsqueeze(-1))
    PSF = PSF / max1

    return PSF


def compute_PR_err(opd, PSF_sample_scale,valid_mask = None):
    pad_times = 10
    # inten_2d = torch.zeros(opd.shape).cuda()
    # mask = (torch.isnan(opd) | torch.isinf(opd))
    if valid_mask!=None:
        mask = valid_mask

    sample_opd = opd.shape[-1]
    # opd = F.interpolate(opd,(sample_opd*opd_chazhi_times,sample_opd*opd_chazhi_times))

    inten_2d = torch.where(mask, 1, 0)
    if PSF_sample_scale>opd.shape[-1]:
        padding = (0, PSF_sample_scale - opd.shape[-1], 0, PSF_sample_scale - opd.shape[-1])
        opd = F.pad(opd, padding, "constant", 0)
        inten_2d = F.pad(inten_2d, padding, "constant", 0)
    # opd = pad_or_interpolate_tensor(opd,pad_times*opd.shape[-1],pad_times*opd.shape[-1],inter=True)

    P = inten_2d * torch.exp(1j * opd * 2 * torch.pi)

    # 对最后两个维度 (h, w) 做 FFT
    fft_P = torch.fft.fft2(P, dim=(-2, -1))  # 仅在 h 和 w 维度做 FFT

    # 计算 FPR（频域功率谱）
    FPR = fft_P * torch.conj(fft_P)  # 点乘共轭

    autocorr = torch.fft.ifft2(FPR, dim=(-2, -1))#.real  # 逆FFT得到自相关
    autocorr = torch.fft.fftshift(torch.fft.fftshift(autocorr, dim=-1), dim=-2)
    PSF = autocorr.abs()**2 + autocorr.imag**2#
    # 找到最大值并归一化
    max1 = torch.max(torch.max((PSF), dim=-1, keepdim=True).values, dim=-2, keepdim=True).values
    # sum1 =  (torch.sum( torch.sum(PSF,dim=-1),dim=-1).unsqueeze(-1).unsqueeze(-1))
    PSF = PSF / max1

    return PSF


def generate_sensor_psf(PSF, half_apture_max, sample_delta, PSF_scale, sample_per_fov_psf, n_PSF_sensor_pixel,
                        PSF_sample_scale,opd_chazhi_times,target_efl,wave_sys,pool=True,wave_num=-1,center_replace = 0.000):
    # efl = torch.tensor([[[5.0271], [4.9999], [4.9376]]]).to(PSF.device)
    # tensor([[[99.9069],
    #          [99.9734],
    #          [100.0011]]], device='cuda:0')
    # wave_sys = torch.tensor([[0.6563, 0.58756, 0.4861]])
    # wave_sys = (wave_sys / 1000).unsqueeze(-1).unsqueeze(-1)
    if wave_num!=-1:
        wave_sys = wave_sys[:,wave_num:wave_num+1,:]
    wave_number = PSF.shape[1]

    # 输入[batch,wave,field,sample,sample]的PSF，将PSF转换成用于联合优化的3*3或者规定conv_n * conv_n的卷积核。
    # 给定最大点列图尺寸，如24um，和探测器尺寸，如8um,则要将PSF每8um求和，得到3*3的卷积核。
    # 先计算PSF每个像素代表的物理尺寸及PSF最大尺寸，要求采样点数是奇数，这样能保证对称性
    # 对于给定的孔径和焦距、波长，PSF每个采样点代表的频率尺寸是固定的， 也就是指定点列图尺寸，可以直接确定需要多少采样点
    # psf_axis_max = 1 / 2 / (lens_args.half_apture_max*2 /  sample_delta) * wave_sys[0][wave_idx][0][0] * efl

    # kernel = (torch.ones(1,  field_num, sample_per_fov_psf, sample_per_fov_psf) / sample_per_fov_psf ** 2).cuda()

    for i in range(wave_number):

        psf_axis_max = 1 / 2 * (sample_delta - 1) *opd_chazhi_times* wave_sys[0][i][0][0] * target_efl/ (
                half_apture_max * 2*2)
        # 每个采样点之间的物理尺寸
        pixel_sacle_of_psf = wave_sys[0][i][0][0] * target_efl / (
                (PSF_sample_scale - 1) * half_apture_max * 2 / (
                sample_delta - 1)/opd_chazhi_times)/2
        # psf_axis_max = 1 / 2 * ( sample_delta-1) * wave_sys[0][i][0][0] * lens_args.target_efl/ (lens_args.half_apture_max * 2)
        # # 每个采样点之间的物理尺寸
        # pixel_sacle_of_psf = wave_sys[0][i][0][0] * lens_args.target_efl / ((PSF_sample_scale-1) * lens_args.half_apture_max*2 / ( sample_delta-1))

        # 计算需要截取的数据的起点和终点
        # 起点，最小是 - PSFmax,需要的是PSF_scale/2，因此要计算第几个点开始，其空间坐标大于-PSF_scale/2
        edge = int(torch.ceil((psf_axis_max - PSF_scale / 2) / pixel_sacle_of_psf))


        center_replace_num = int(torch.ceil(center_replace / pixel_sacle_of_psf))

        # if edge>PSF.shape[-1]//2
        if edge > 0:
            PSF_i = PSF[:, i:i + 1, edge:-edge, edge:-edge]
        else:
            PSF_i = PSF[:, i:i + 1, :, :]


        if center_replace==0:
            try:
                output_tensor = F.interpolate(PSF_i[:, :, :, :], size=
                (sample_per_fov_psf * n_PSF_sensor_pixel,
                 sample_per_fov_psf * n_PSF_sensor_pixel), mode='bilinear', align_corners=False)
            except:
                print('psf interpolate error')

            if i == 0:
                PSF_sensor = torch.zeros(
                    [PSF.shape[0], wave_number, output_tensor.shape[-1], output_tensor.shape[-1]]).to(PSF.device)
                PSF_sensor[:, i:i + 1] = output_tensor
            else:
                PSF_sensor[:, i:i + 1] = output_tensor
        else:
            PSF_i = shift_tensor(PSF_i, center_replace_num)
            try:
                output_tensor = F.interpolate(PSF_i[:, :, :, :], size=
                (sample_per_fov_psf * n_PSF_sensor_pixel,
                 sample_per_fov_psf * n_PSF_sensor_pixel), mode='bilinear', align_corners=False)
            except:
                print('psf interpolate error')

            PSF_sensor = output_tensor

    # PSF_sensor = PSF_sensor.permute(0, 2, 1, 3, 4)
    f, c, h, w = PSF_sensor.shape

    if pool==True:
        sum_pooling = nn.AvgPool2d((sample_per_fov_psf, sample_per_fov_psf),
                                   stride=sample_per_fov_psf)
        PSF_sensor = sum_pooling(PSF_sensor) * (sample_per_fov_psf ** 2)


    PSF_sensor = PSF_sensor / (torch.sum(torch.sum(PSF_sensor, dim=-1), dim=-1).unsqueeze(-1).unsqueeze(-1))

    return PSF_sensor

def zernike2opd(coff, cart, half_apture_max, target_efl, sample_delta, sensor_pixel, PSF_scale, fre_psf_min,wave_num=-1):
    # 输入coff[field_num,c,coeff_num],输出对应的psf_sensor
    f,c,_ = coff.shape
    coff = coff.reshape(-1,coff.shape[-1])
    opd = cart.eval_grid(coff, matrix=True)
    n_PSF_sensor_pixel, D_for_PSF, PSF_sample_scale, sample_per_fov_psf ,opd_chazhi_times\
        = PSF_para_init(half_apture_max, target_efl, sample_delta, sensor_pixel, PSF_scale=PSF_scale,
                        fre_psf_min=fre_psf_min, chazhi_num=1)
    # 计算 PSF，这个是正确的
    PSF = compute_PR(opd, PSF_sample_scale,valid_mask = cart.valid_mask)
    PSF = PSF.contiguous().view(f,c,PSF.shape[-1],PSF.shape[-1])
    return PSF

# def zernike2psf_sensor(coff, cart, half_apture_max, target_efl, sample_delta, sensor_pixel, PSF_scale, fre_psf_min,wave_num=-1,return_opd=False):
def zernike2psf_sensor(coff, cart, half_apture_max, sample_per_fov_psf, sample_delta, opd_chazhi_times, PSF_scale,n_PSF_sensor_pixel,PSF_sample_scale,inter_opd_mask,target_efl,wave_sys,
                       wave_num=-1, return_opd=False,light_noise=0,center_replace =0.0,pool=True):
    # 输入coff[field_num,c,coeff_num],输出对应的psf_sensor
    f,c,_ = coff.shape
    coff = coff.reshape(-1,coff.shape[-1])
    opd = cart.eval_grid(coff, matrix=True)
    opd = opd.contiguous().view(-1, c, sample_delta, sample_delta) + light_noise

    # opd = F.interpolate(opd,(sample_delta*opd_chazhi_times,sample_delta*opd_chazhi_times),mode='bicubic',align_corners=True)
    # opd = F.interpolate(opd,(sample,sample),mode='nearest')

    # opd = torch.where(inter_opd_mask,opd,0.)

    if return_opd==True:
        return opd
    else:
        # 计算 PSF，这个是正确的
        PSF = compute_PR(opd, PSF_sample_scale,cart.valid_mask)
        # 取值这里出错了,为什么放进去之间翻转一下就好了呢？？？
        PSF_sensor = generate_sensor_psf(PSF, half_apture_max, sample_delta, PSF_scale, sample_per_fov_psf,
                                         n_PSF_sensor_pixel, PSF_sample_scale,opd_chazhi_times,target_efl,
                                         wave_sys,wave_num=wave_num,center_replace=center_replace,pool=pool)
        return PSF_sensor


def opd2psf_sensor(opd, cart, half_apture_max, sample_per_fov_psf, sample_delta, opd_chazhi_times, PSF_scale,n_PSF_sensor_pixel,PSF_sample_scale,inter_opd_mask,target_efl,wave_sys,
                       wave_num=-1, return_opd=False,center_replace = 0.000,pool=True):
    # 输入coff[field_num,c,coeff_num],输出对应的psf_sensor


    # opd = F.interpolate(opd,(sample_delta*opd_chazhi_times,sample_delta*opd_chazhi_times),mode='bicubic',align_corners=True)
    # opd = F.interpolate(opd,(sample,sample),mode='nearest')

    # opd = torch.where(inter_opd_mask,opd,0.)

    if return_opd==True:
        return opd
    else:
        # 计算 PSF，这个是正确的
        PSF = compute_PR(opd, PSF_sample_scale,cart.valid_mask)
        # 取值这里出错了,为什么放进去之间翻转一下就好了呢？？？
        PSF_sensor = generate_sensor_psf(PSF, half_apture_max, sample_delta, PSF_scale, sample_per_fov_psf,
                                         n_PSF_sensor_pixel, PSF_sample_scale,opd_chazhi_times,target_efl,wave_sys,wave_num=wave_num,center_replace=center_replace,pool=pool)
        return PSF_sensor

def zernike2psf_sensor_by_FC(coff,model1,model2,model3):
    psf_sensor0 = model1(coff[:,0:1,:])
    psf_sensor1 = model2(coff[:,1:2,:])
    psf_sensor2 = model3(coff[:,2:3,:])
    psf_sensor = torch.cat((psf_sensor0,psf_sensor1,psf_sensor2),dim=1)
    f,c,num = psf_sensor.shape
    k = int(num**0.5)

    psf_sensor = psf_sensor.contiguous().view(f,c,k,k)
    return psf_sensor

def squr_mask(full_num,center_num=-1,sqre=False):
    # 首先产生一个方块，然后只让中间的为True
    k = int(full_num**0.5)

    squr = torch.zeros(k,k).cuda()
    center = k//2
    if center_num>center:
        center_num = center
    if center_num!=-1:
        squr[center - center_num:center+center_num+1,center - center_num:center+center_num+1] = 1.
    elif center_num==-2:
        pass
    else:
        squr[:] = 1
    if sqre==False:
        mask = (squr==1).view(-1)
    else:
        mask = (squr==1)
    return mask


def inscribed_circle_polar(N: int, dtype: torch.dtype = torch.float64,squr=False) -> torch.Tensor:
    """
    Generate a tensor (N, N, 2) of polar coords for an inscribed circle.

    - Centered at grid center, radius = (N-1)/2.
    - For each (i,j), compute x = j-cx, y = cy-i.
    - r = sqrt(x^2 + y^2), theta = atan2(y, x).
    - Inside circle: [r, theta]; outside: [nan, nan].

    Parameters:
        N: grid size
        device: torch.device
        dtype: numeric type

    Returns:
        torch.Tensor of shape (N, N, 2)
    """
    N = int(N**0.5)
    coords = torch.arange(N, dtype=dtype).cuda()
    cx = (N-1) / 2.0
    cy = (N-1) / 2.0
    j, i = torch.meshgrid(coords, coords, indexing='xy')  # j cols, i rows
    x = j - cx
    y = cy - i
    r = torch.sqrt(x**2 + y**2)
    theta = torch.atan2(y, x)
    out = torch.empty(N, N, 2, dtype=dtype).cuda()
    if squr==False:
        radius_max = cx

        # stack and mask

        mask = r <= radius_max
        out[..., 0] = torch.where(mask, r, torch.nan) /radius_max
        out[..., 1] = torch.where(mask, theta, torch.nan)
    else:
        out[..., 0] = r/r.max()
        out[..., 1] = theta

    return out


def maks_2D( sample_delta):
    # opd[op_args.N,rn_num,field_num,nm]
    sample_delta = int(sample_delta)
    xgrid = torch.linspace(-1, 1, (sample_delta))
    ygrid = torch.linspace(-1, 1, (sample_delta))

    mesh_xy = torch.meshgrid(xgrid, ygrid)
    xgrid = mesh_xy[0].reshape(1, -1)
    ygrid = mesh_xy[1].reshape(1, -1)

    radius = (xgrid ** 2 + ygrid ** 2)
    mask = radius <= (1)
    mask = mask.view([1, sample_delta, sample_delta])
    mask = mask.view([1, sample_delta, sample_delta])

    return mask[0].cuda()


def rand_phase(cart,size=1):
    coeff = torch.zeros((1,36)).cuda()
    coeff[:,:8] = 1 * size
    phase_recon = cart.eval_grid(coeff, matrix=True)
    return phase_recon.unsqueeze(0)


def regenerate_opd_by_zernike(opd,cart,p_err=False):
    f,c,sample_delta,_ = opd.shape
    coff = cart.fit_cart_grid(opd.reshape(-1, sample_delta, sample_delta))
    coff[:,:1] = 0

    opd_recons = cart.eval_grid(coff, matrix=True)
    opd_recons = opd_recons.contiguous().view(-1, c, sample_delta, sample_delta)
    # opd_recons = torch.where(inter_opd_mask,opd_recons,0.)

    pvt_opd = (torch.max(opd[:,:,cart.valid_mask], dim=-1).values - torch.min(opd[:,:,cart.valid_mask], dim=-1).values)
    pvt_opd_re = (torch.max(opd_recons[:,:,cart.valid_mask], dim=-1).values - torch.min(opd_recons[:,:,cart.valid_mask], dim=-1).values)

    if p_err==True:
        print('recons err: ',(pvt_opd_re - pvt_opd).abs().mean())
    return opd_recons


def train_mlp_with_multi_opd(mlp_model,coff_ideal,field_idx,epoch=2000):
    optimizer = optim.Adam(mlp_model.parameters(), lr=1e-4, betas=(0.9, 0.99))
    # field_idx = field_idx[:,:,0].flatten().unsqueeze(0)

    with torch.enable_grad():
        for i in range(epoch):
            mlp_model.zero_grad()

            coff_out = mlp_model(field_idx)

            loss = F.mse_loss(coff_out[:,:,:,1:],coff_ideal[:,:,:,1:])

            loss.backward()

            optimizer.step()

            if i%100==0:
                print(i,':',loss.item())

    return mlp_model

def train_mlp_with_ideal_opd(mlp_model,coff_ideal,field_idx):
    optimizer = optim.Adam(mlp_model.parameters(), lr=1e-4, betas=(0.9, 0.99))
    # field_idx = field_idx[:,:,0].flatten().unsqueeze(0)
    with torch.enable_grad():
        for i in range(2000):
            mlp_model.zero_grad()

            coff_out = mlp_model(field_idx)

            loss = F.mse_loss(coff_out[:,:,1:],coff_ideal[:,:,1:])

            loss.backward()

            optimizer.step()

            if i%100==0:
                print(i,':',loss.item())

    return mlp_model

    # print(1)

def train_mlp_with_ideal_opd_batched(mlp_model,coff_ideal,field_idx,epoch=2000):
    optimizer = optim.Adam(mlp_model.parameters(), lr=1e-4, betas=(0.9, 0.99))
    # field_idx = field_idx[:,:,0].flatten().unsqueeze(0)
    with torch.enable_grad():
        for i in range(epoch):
            mlp_model.zero_grad()

            coff_out = mlp_model(field_idx)

            loss = F.mse_loss(coff_out[:,:,:,1:],coff_ideal[:,:,:,1:])

            loss.backward()

            optimizer.step()

            if i%100==0:
                print(i,':',loss.item())

    return mlp_model

    # print(1)

def seed_torch(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # 为CPU设置随机种子
    torch.cuda.manual_seed(seed)  # 为当前GPU设置随机种子（只用一块GPU）
    torch.cuda.manual_seed_all(seed)  # 为所有GPU设置随机种子（多块GPU）
    torch.backends.cudnn.deterministic = True  # NVD深度训练加速算法库
seed_torch(0)

def pic_2_patch(pic, field_num_imaging, edge_times=1.4, n_PSF_sensor_pixel=7):
    #  pad_for_extra是额外裁剪的尺寸
    # pad_for_cut_left是为了裁下来每个Patch一般大，在pic上增加的左右填充
    # 这个是每个块应该的大小，也就是步长
    patch_size = math.ceil(pic.shape[-1] / field_num_imaging)
    pad_for_extra = math.ceil(patch_size * (edge_times - 1) / 2)

    # 然后加上2，是为了防止卷积对边缘造成的图像变暗，因此新的尺寸是每个块的尺寸
    patch_for_resize = patch_size + 2 * pad_for_extra + 2 * (n_PSF_sensor_pixel // 2)
    # 因为取大的缘故，可以认为要变形的图片尺寸为N_resize =  patch_size * n + 2*pad_for_extra,因此将原图左右两侧分别pad extra,因为等尺寸卷积会使得四角亮度下降，因此还需每个块要再多n//2
    N_resize = patch_size * field_num_imaging + 2 * pad_for_extra + 2 * (n_PSF_sensor_pixel // 2)
    pad_for_cut_left = math.ceil((N_resize - pic.shape[-1]) / 2)
    pad_for_cut_right = (N_resize - pic.shape[-1]) // 2
    # 因为中间块为了防止边界变暗，取块变大了，两边也应该对应增加 n//2
    padding = (pad_for_cut_left, pad_for_cut_right, pad_for_cut_left, pad_for_cut_right)
    pic_for_cut = F.pad(pic, padding, "constant", 0)
    pic_new_size = torch.zeros((pic.shape[0], pic.shape[1], field_num_imaging ** 2, patch_for_resize, patch_for_resize)).cuda()
    for i in range(field_num_imaging):
        for j in range(field_num_imaging):
            pic_new_size[:, :, i * field_num_imaging + j] = pic_for_cut[:, :,
                                                            patch_size * i:patch_size * i + patch_for_resize,
                                                            patch_size * j:patch_size * j + patch_for_resize]


    pic_new_size = pic_new_size[:, :, :, n_PSF_sensor_pixel // 2:-(n_PSF_sensor_pixel // 2),
                   n_PSF_sensor_pixel // 2:-(n_PSF_sensor_pixel // 2)]
    return pic_new_size, pad_for_cut_left, pad_for_cut_right, pad_for_extra, pic_for_cut.shape, patch_size

def patch2pic(sim_image, pad_for_cut_left, pad_for_cut_right, pic_for_cut_shape, patch_stride, pad_for_extra,
              n_PSF_sensor_pixel):
    # sim_image[B,C,field,p,p],p左右两端
    # 先生成一个拼接后的图片相同尺寸的零值
    pic_final = torch.zeros((pic_for_cut_shape[0], pic_for_cut_shape[1],
                             pic_for_cut_shape[2] - 2 * (n_PSF_sensor_pixel // 2),
                             pic_for_cut_shape[2] - 2 * (n_PSF_sensor_pixel // 2))).cuda()
    pic_final_test = torch.zeros((pic_for_cut_shape[0], pic_for_cut_shape[1],
                                  pic_for_cut_shape[2] - 2 * (n_PSF_sensor_pixel // 2),
                                  pic_for_cut_shape[2] - 2 * (n_PSF_sensor_pixel // 2))).cuda()
    field_num_imaging = int(sim_image.shape[2] ** 0.5)
    avg_idx = generate_overlap_flat(sim_image.shape, pad_for_extra)
    for i in range(field_num_imaging):
        for j in range(field_num_imaging):
            pic_final[:, :, patch_stride * i:patch_stride * i + sim_image.shape[-1],
            patch_stride * j:patch_stride * j + sim_image.shape[-1]] += sim_image[:, :,
                                                                        i * field_num_imaging + j] * avg_idx
            pic_final_test[:, :, patch_stride * i:patch_stride * i + sim_image.shape[-1],
            patch_stride * j:patch_stride * j + sim_image.shape[-1]] += avg_idx

    # 边缘被乘以权重导致变暗了，需要除回去
    avg_recover = generate_overlap_flat(pic_final.shape, pad_for_extra)
    pic_final = pic_final / avg_recover
    pic_final = pic_final[:, :,
                pad_for_cut_left - (n_PSF_sensor_pixel // 2):-pad_for_cut_right + (n_PSF_sensor_pixel // 2),
                pad_for_cut_left - (n_PSF_sensor_pixel // 2):-pad_for_cut_right + (n_PSF_sensor_pixel // 2)]

    return pic_final


def generate_overlap_flat(shape, pad_for_extra):
    # 生成一个权重图，用来图像拼接的时候平滑交接处
    init = torch.ones(1, shape[-1]).cuda()
    pad_for_extra = pad_for_extra * 2
    for i in range(pad_for_extra):
        init[0, i] = (i + 1) / (pad_for_extra + 1)
        init[0, -i - 1] = (i + 1) / (pad_for_extra + 1)
    init_x = init.repeat(shape[-1], 1)
    init_y = torch.rot90(init_x, k=-1)
    avg_value = init_x * init_y

    return avg_value.unsqueeze(0).unsqueeze(0)

#输入PSF_imaging为[1,全视场PSF数量，波段数量，卷积核尺寸K，K]
# pic是[b.c.h.w]维度的图片。n_PSF_sensor_pixel是卷积核尺寸K，return_pic模拟成像后是否拼起来，否的话，每个视场的图片是分开的，也就是尺寸为[全视场PSF数量,c,small_h,small_w]
# field_num四分之一像面采了多少视场，比如全视场10*10.然后在y方向采的0-10采了5个，那么field_num=5,
# 全视场PSF数量 = （2 * field_num - 1）^2

def simulate_imaging_by_fft(PSF_imaging, pic,return_pic=True):
    PSF_imaging = PSF_imaging.unsqueeze(0)
    # 这个函数仅模拟图像边缘，并给出模拟图像和基准图像边缘的图像对
    # PSF_imaging[1,field_num,C,n,n]， pic[B_pic,C,H,W]
    # 先把图片旋转180度
    # show_rgb(pic[0],flip=False)
    # print(PSF_imaging.shape)
    _,psf_num,C,n_PSF_sensor_pixel,_ = PSF_imaging.shape
    field_num_imaging = int(psf_num**0.5)

    B,_,H,W = pic.shape
    # 这里旋转90度，可能模拟的是成像的翻转过程
    # pic = torch.rot90(torch.rot90(pic, k=-1, dims=(-2, -1)), k=-1, dims=(-2, -1))
    PSF_imaging = PSF_imaging.repeat_interleave(B,dim=0).contiguous().view((B*psf_num,C, n_PSF_sensor_pixel,n_PSF_sensor_pixel))

 # 模拟成像视场采样点数量
    # 需要把图片裁剪成 field_num_imaging * field_num_imaging个patch，每个Patch的像素点数量 = H/field_num_imaging * 1.2
    edge_extra = 1.4
    pic_new_size, pad_for_cut_left, pad_for_cut_right, pad_for_extra, pic_for_cut_shape, patch_stride \
        = pic_2_patch(pic, field_num_imaging, edge_extra, n_PSF_sensor_pixel)
    # 图片变形后尺寸为[B_pic,C,field_num_imaging**2,H,W],卷积核尺寸为[field_num,C,n,n]
    # 再次变形，卷积核为[field_num *c,1,n,n]，图片应当变成
    # PSF_imaging[field_num,C,n,n] 变成 PSF_imaging[C，field_num,n,n]
    # 通道在前，分块在后

    pic_new_size = pic_new_size.transpose(1,2).contiguous().view((B*psf_num, C ,pic_new_size.shape[-2], pic_new_size.shape[-1]))
    # 测试代码
    # PSF_imaging = torch.zeros(PSF_imaging.shape).to('cpu')
    # PSF_imaging[:,:,3,3] = 1

    sim_image = fft_conv(pic_new_size,PSF_imaging)

    #sim_image = F.conv2d(pic_new_size, PSF_imaging, groups=C*psf_num)

    # 卷积后的结果变形回[B,c,field,n,n]
    sim_image = sim_image.view((B,psf_num, C, sim_image.shape[-2], sim_image.shape[-1])).transpose(1,2)
    if return_pic==True:
        sim_image = patch2pic(sim_image, pad_for_cut_left, pad_for_cut_right, pic_for_cut_shape, patch_stride,
                               pad_for_extra, n_PSF_sensor_pixel)
        # sim_image = torch.rot90(torch.rot90(sim_image, k=-1, dims=(-2, -1)), k=-1, dims=(-2, -1))
        return sim_image
    # 将卷积后的结果拼接成原始图像
    else:
        return sim_image,pad_for_cut_left, pad_for_cut_right, pic_for_cut_shape, patch_stride,pad_for_extra

def fft_conv(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """
    频域卷积 (支持逐样本、逐通道独立核)
    输入:
        x:      [B, C, H, W]
        kernel: [B, C, K, K]
    输出:
        [B, C, H, W]
    """
    B, C, H, W = x.shape
    K = kernel.shape[-1]
    pad = K // 2  # 保持输出尺寸与输入相同

    # 1. 填充输入和核到 (H + K -1, W + K -1)
    x_pad = F.pad(x, (0, K - 1, 0, K - 1))  # [B, C, H+K-1, W+K-1]
    kernel_pad = F.pad(torch.flip(kernel, [-2, -1]), (0, W - 1, 0, H - 1))  # 翻转核 + 填充


    # 2. FFT变换
    x_fft = torch.fft.fft2(x_pad)  # [B, C, H+K-1, W+K-1]
    kernel_fft = torch.fft.fft2(kernel_pad)  # [B, C, H+K-1, W+K-1]

    # 3. 频域相乘 + 逆变换
    output_pad = torch.fft.ifft2(x_fft * kernel_fft).real  # [B, C, H+K-1, W+K-1]

    # 4. 裁剪到与空间卷积相同的输出尺寸
    output = output_pad[..., pad:H + pad, pad:W + pad]  # [B, C, H, W]
    return output

# class ZernikeMLP(nn.Module):
#     def __init__(self, field_num, wave_num, zernike_coff_num, hidden_dim=128):
#         """
#         三层感知机模型
#         输入: [field_num,2]  (压平的视场方阵)
#         输出: [field_num, wave_num, zernike_coff_num] (Zernike系数)
#
#         参数:
#             field_num: 视场点数
#             wave_num: 波长数
#             zernike_coff_num: Zernike系数数量
#             hidden_dim: 隐藏层维度 (默认512)
#         """
#         super(ZernikeMLP, self).__init__()
#         self.field_num = field_num
#         self.wave_num = wave_num
#         self.zernike_coff_num = zernike_coff_num
#
#         # 输入层：处理视场特征
#         self.input_fc = nn.Linear(field_num, hidden_dim)
#
#         # 隐藏层：学习非线性映射
#         self.hidden_fc = nn.Linear(hidden_dim, hidden_dim)
#
#         # 输出层：预测三维Zernike系数
#         self.output_fc = nn.Linear(
#             hidden_dim,
#             field_num * wave_num * zernike_coff_num
#         )
#
#         # 激活函数
#         self.relu = nn.ReLU()
#
#     def forward(self, x):
#         # 输入形状: [batch_size, field_num]
#         batch_size = x.shape[0]
#
#         # 第一层：全连接 + ReLU
#         x = self.relu(self.input_fc(x))  # -> [batch_size, hidden_dim]
#
#         # 第二层：全连接 + ReLU
#         x = self.relu(self.hidden_fc(x))  # -> [batch_size, hidden_dim]
#
#         # 第三层：输出层 (无激活函数)
#         x = self.output_fc(x)  # -> [batch_size, field_num*wave_num*zernike_coff_num]
#
#         # 重塑为四维张量
#         x = x.view(
#             batch_size,
#             self.field_num,
#             self.wave_num,
#             self.zernike_coff_num
#         )  # -> [batch_size, field_num, wave_num, zernike_coff_num]
#         x = x[:,0]
#         x[:,:,:1].data *= 0.
#
#         return x
class ZernikeMLP(nn.Module):
    def __init__(self, wave_num, zernike_coff_num, hidden_dim=128):
        """
        输入: [batch, field_num, 2] (视场点坐标)
        输出: [batch, field_num, wave_num, zernike_coff_num] (Zernike 系数)

        参数:
            wave_num: 波长数
            zernike_coff_num: Zernike 系数数
            hidden_dim: 隐藏层维度
        """
        super(ZernikeMLP, self).__init__()
        self.wave_num = wave_num
        self.zernike_coff_num = zernike_coff_num

        self.input_fc = nn.Linear(2, hidden_dim)
        self.hidden_fc = nn.Linear(hidden_dim, hidden_dim)
        self.output_fc = nn.Linear(hidden_dim, wave_num * zernike_coff_num)

        self.relu = nn.ReLU()
    def _init_weights(self):
        # 对每个Linear层做正交初始化
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.orthogonal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    def forward(self, x):
        # x: [batch, field_num, 2]
        batch_size, field_num, _ = x.shape

        x = self.relu(self.input_fc(x))  # -> [batch, field_num, hidden_dim]
        x = self.relu(self.hidden_fc(x))  # -> [batch, field_num, hidden_dim]
        x = self.output_fc(x)  # -> [batch, field_num, wave_num * zernike_coff_num]

        # reshape 成最终输出
        x = x.view(batch_size, field_num, self.wave_num, self.zernike_coff_num)

        # 按需处理，例如置 0 某些系数
        x[:, :, :, 0] = 0.0  # 如果你想让第 0 个 zernike 系数为 0

        return x


class BatchedZernikeMLP(nn.Module):
    def __init__(self, batch_size, field_num, wave_num, zernike_coff_num, hidden_dim=128):
        super().__init__()
        self.batch_size = batch_size
        self.field_num = field_num
        self.wave_num = wave_num
        self.zernike_coff_num = zernike_coff_num
        self.hidden_dim = hidden_dim

        # 初始化每个 batch 的独立参数
        self.input_w = nn.Parameter(torch.randn(batch_size, 2, hidden_dim) * 0.01)
        self.input_b = nn.Parameter(torch.zeros(batch_size, 1, hidden_dim))

        self.hidden_w = nn.Parameter(torch.randn(batch_size, hidden_dim, hidden_dim) * 0.01)
        self.hidden_b = nn.Parameter(torch.zeros(batch_size, 1, hidden_dim))

        self.output_w = nn.Parameter(torch.randn(batch_size, hidden_dim, wave_num * zernike_coff_num) * 0.01)
        self.output_b = nn.Parameter(torch.zeros(batch_size, 1, wave_num * zernike_coff_num))

        self.relu = nn.ReLU()

    def forward(self, x):
        # x: [batch, field_num, 2]

        # input layer: [batch, field_num, hidden_dim]
        x = torch.bmm(x, self.input_w) + self.input_b
        x = self.relu(x)

        # hidden layer: [batch, field_num, hidden_dim]
        x = torch.bmm(x, self.hidden_w) + self.hidden_b
        x = self.relu(x)

        # output layer: [batch, field_num, wave_num * zernike_coff_num]
        x = torch.bmm(x, self.output_w) + self.output_b

        # reshape to [batch, field_num, wave_num, zernike_coff_num]
        x = x.view(self.batch_size, self.field_num, self.wave_num, self.zernike_coff_num)

        return x

class zernike_loss:
    def __init__(self, opd_path='psf/opd_n_f', cart=None, N=40,op_mask=None,wave_min=0,wave_max=3,light_noise=0):
        """初始化时调用生成函数创建实例属性"""
        self.light_noise =  light_noise
        self.generate_values(opd_path, cart, N,op_mask,wave_min=wave_min,wave_max=wave_max)  # 调用初始化函数
    def delta_sum0(self,sumdata):
        # 求和数值基本不变
        z_ideal = sumdata[0, :]
        z_min = sumdata[:, :].min(dim=0).values
        z_max = sumdata[:, :].max(dim=0).values
        return z_ideal,z_min,z_max

    def delta_sum0_loss(self,coffdata,coffmax,coffmin):
        # 求和数值基本不变
        z = coffdata[:, :].sum(dim=0)
        loss_z = boundary_loss(z, coffmax, coffmin)
        return loss_z
    def theta_rule(self,coffdata):
        # 相对视场求和基本为0
        center = coffdata.shape[1] // 2
        z_sum = (coffdata[:, :center, :] + torch.flip(coffdata[:, center + 1:, :], dims=[1]))
        ideal_sum = z_sum[0]
        z_change = z_sum - z_sum[0:1]
        z_change_max = z_change.max(dim=0).values
        z_change_min = z_change.min(dim=0).values
        return ideal_sum,z_change_max,z_change_min


    def theta_rule_loss(self,coffdata,ideal,changemax,changemin):
        # 相对视场改变量求和基本为0
        z_diff = (coffdata[:self.center, :] + torch.flip(coffdata[self.center + 1:, :], dims=[0]))-ideal
        loss_z = boundary_loss(z_diff, changemax, changemin)
        return loss_z

    def theta2_rule(self,coffdata):
        # 相对视场求和基本为0
        center = coffdata.shape[1] // 2
        z_change = (coffdata[:, :, :] - coffdata[0:1, :, :])
        z_diff = (z_change[:, :center, :] - torch.flip(z_change[:, center + 1:, :], dims=[1]))

        z_change_max = z_diff.max(dim=0).values
        z_change_min = z_diff.min(dim=0).values

        return z_change_max,z_change_min

    def theta2_rule_loss(self, coffdata,ideal,z_change_max,z_change_min):

        # 系数改变量相对视场之间的差不能差太大
        z = coffdata - ideal
        z_diff = z[:self.center,:] - torch.flip(z[self.center + 1:, :], dims=[0])
        loss_z = boundary_loss(z_diff, z_change_max, z_change_min)
        return loss_z

    def change_const(self,coffdata):
        z_change = (coffdata[:, :, :] - coffdata[0:1, :, :])
        z_ideal = coffdata[0, :, :]
        # 50个例子中，每个例子的，所有视场中，改变最大的值和最小的值，并记录最大的一个差
        z_change_max = z_change.max(dim=1).values
        z_change_min = z_change.min(dim=1).values
        z_change_cons = (z_change_max - z_change_min).max(dim=0).values
        return z_ideal,z_change_cons

    def change_const_loss(self,coffdata,ideal,z_change_cons):
        # 系数改变量的最大最小值之差不能太大
        z = coffdata - ideal
        z_change = z.max(dim=0).values - z.min(dim=0).values
        loss_z = F.relu(z_change - z_change_cons)

        return loss_z

    def generate_values(self, opd_path, cart, N,op_mask,wave_min=0,wave_max=3):
        self.op_mask = op_mask
        """生成三个随机属性值的函数"""
        N_cal = N // 10
        opd = process_opd(opd_path + str(0) + '.mat').cuda()[op_mask][:, wave_min:wave_max]
        # opd = regenerate_opd_by_zernike(opd, cart, p_err=False)

        # light_noise = torch.randn_like(opd[:1]) * 1

        mask = maks_2D(35)
        for i in range(N):  # N 为文件数量
            file_name = opd_path + str(i) + '.mat'
            # 读取数据
            opd = process_opd(file_name).cuda()[op_mask][:,wave_min:wave_max]
            # opd[:,:,cart.valid_mask] += self.light_noise.repeat_interleave(opd.shape[0],dim=0)[:,:,cart.valid_mask]
            opd[:, :, cart.valid_mask] = opd[:, :, cart.valid_mask] - opd[:, :, cart.valid_mask].mean(dim=-1,
                                                                                                            keepdim=True)

            # opd = regenerate_opd_by_zernike(opd, cart, p_err=False)
            # opd[:,:,cart.valid_mask] = opd[:,:,cart.valid_mask] + light_noise[:,:,cart.valid_mask]


            # opd = torch.where(torch.isinf(opd), torch.nan, opd)
            # 执行批量拟合
            if i==0:
                opd_std = opd.std(dim=(-2,-1)).unsqueeze(0)
                # opd_pvt[i] = opd.std(dim=(-2, -1))
                opd_1 = opd[:,:,mask]
                opd_pvt = (torch.max(opd_1, dim=-1).values - torch.min(opd_1, dim=-1).values).unsqueeze(0)
            else:
                opd_std = torch.cat((opd_std,opd.std(dim=(-2,-1)).unsqueeze(0)),dim=0)
                opd_1 = opd[:,:,mask]
                opd_pvt = torch.cat((opd_pvt,(torch.max(opd_1, dim=-1).values - torch.min(opd_1, dim=-1).values).unsqueeze(0)),dim=0)


            coefficients, errors = batch_zernike_fit(opd, cart)
            if i == 0:
                coff_list = torch.zeros((N, opd.shape[0], opd.shape[1], coefficients.shape[-1])).cuda()

            # z0 平移项  z4离焦：coff_list[:,:,0,:].sum(axis=1)
            # z1 z2 xy倾斜：torch.var((coff_list[:,:,0,2] - coff_list[0:1,:,0,2]),axis=-1) 和 coff_list[:,:,0,1] - coff_list[0:1,:,0,1]
            # z4 90度色散：sum_z4 = coff_list[:,:84,0,4] + torch.flip(coff_list[:,85:,0,4],axis=-1)   sum_z4 - sum_z4[0:1]
            # z6 慧差 coff_list[:,:,0,6] - coff_list[0:1,:,0,6]

            # 结果解析
            # print('opd mean ',opd[:,:,cart.valid_mask].abs().mean())
            # print(f"误差矩阵形状: {torch.mean(torch.abs(errors))}")  # 应显示 (5, 3)
            coff_list[i] = coefficients
        _,f,c,_ = coff_list.shape
        coff_list_test = coff_list[N - N_cal:]
        coff_list = coff_list[:N - N_cal]
        # for num in range(50):
        #     plot9(coff_list[num,:,0,:9],save_path='../fig/coff_fig2/cooke50'+str(num)+'.png')
        self.z3_wave10coff_list = coff_list
        k = int(coff_list.shape[1]**0.5)
        coff_sqre = coff_list[:, :, :, 1:10].reshape(coff_list.shape[0], k, k, c, 9).permute(0, 4, 3, 1, 2)
        TV_loss_x = torch.zeros(coff_sqre.shape[1], coff_sqre.shape[2]).cuda()
        TV_loss_y = torch.zeros(coff_sqre.shape[1], coff_sqre.shape[2]).cuda()

        tv_loss_2x = torch.zeros(coff_sqre.shape[1], coff_sqre.shape[2]).cuda()
        tv_loss_2y = torch.zeros(coff_sqre.shape[1], coff_sqre.shape[2]).cuda()
        self.diff_x_max = torch.zeros(coff_sqre.shape[1], coff_sqre.shape[2]).cuda()
        self.diff_y_max = torch.zeros(coff_sqre.shape[1], coff_sqre.shape[2]).cuda()

        for i in range(coff_sqre.shape[1]):
            for j in range(coff_sqre.shape[2]):
                dx,dy= tv_loss(coff_sqre[:, i, j],sep=True)
                self.diff_x_max[i, j] = dx.abs().max()
                self.diff_y_max[i, j] = dy.abs().max()

                TVX = torch.mean(torch.abs(dx), dim=(-2, -1))
                TVY = torch.mean(torch.abs(dy), dim=(-2, -1))
                # tv_loss(coff_sqre[:,i,j]).mean()
                TV_loss_x[i, j], TV_loss_y[i, j] = TVX.max(),TVY.max()
                gx, gy = cal_grad(coff_sqre[:, i, j])
                tv_loss_2x[i, j] = gx.abs().mean(dim=(-2, -1)).max()  # gx.abs().mean()
                tv_loss_2y[i, j] = gy.abs().mean(dim=(-2, -1)).max()  # gy.abs().mean()

        center = coff_list.shape[1] // 2
        self.center = center
        self.TV_loss_x = TV_loss_x
        self.TV_loss_y = TV_loss_y  # /TV_loss.max()#(TV_loss.max() / TV_loss)
        self.tv_loss_2x = tv_loss_2x  # /TV_loss.max()#(TV_loss.max() / TV_loss)
        self.tv_loss_2y = tv_loss_2y  # /TV_loss.max()#(TV_loss.max() / TV_loss)

        coff_list_field_sum = coff_list[:, :, :, :].sum(dim=1)
        self.cofflist = coff_list
        # 0,3,总和不变

        self.z0_ideal, self.z0_min, self.z0_max = self.delta_sum0(coff_list_field_sum[:, :, 0])
        self.z3_ideal, self.z3_min, self.z3_max = self.delta_sum0(coff_list_field_sum[:, :, 3])
        try:
            self.z10_ideal, self.z10_min, self.z10_max = self.delta_sum0(coff_list_field_sum[:, :, 10])
            # z13三阶球差
            self.z13_ideal, self.z13_min, self.z13_max = self.delta_sum0(coff_list_field_sum[:, :, 13])
        except:
            pass



        # 第三项相邻的两个波段之间，该变量应该是有一定规律
        # 波段之间的离焦改变量基本一致。也就是，全视场离焦变化量基本一致
        # z3_diff = coff_list[:,:,:,3] -  coff_list[:1,:,:,3]
        # self.z3_coff_ideal =coff_list[0,:,:,3]
        # if z3_diff.shape[-1]==3:
        #     z3_diff10 = z3_diff[:,:,1] - z3_diff[:,:,0]
        #     z3_diff21 = z3_diff[:,:,2] - z3_diff[:,:,1]
        #     z3_10_change_max = z3_diff10.max(dim=1).values
        #     z3_10_change_min = z3_diff10.min(dim=1).values
        #
        #     self.z3_10_change_cons = (z3_10_change_max - z3_10_change_min).max(dim=0).values
        #     z3_21_change_max = z3_diff21.max(dim=1).values
        #     z3_21_change_min = z3_diff21.min(dim=1).values
        #     self.z3_21_change_cons = (z3_21_change_max - z3_21_change_min).max(dim=0).values

        self.z3_ideal_sum,self.z3_change_max,self.z3_change_min = self.theta_rule(coff_list[:,:,:,3])
        try:

            self.z10_ideal_sum,self.z10_change_max,self.z10_change_min = self.theta_rule(coff_list[:,:,:,10])
            self.z13_ideal_sum,self.z13_change_max,self.z13_change_min = self.theta_rule(coff_list[:,:,:,13])
        except:
            pass

        self.z4_ideal_sum,self.z4_change_max,self.z4_change_min = self.theta_rule(coff_list[:,:,:,4])
        self.z5_ideal_sum,self.z5_change_max,self.z5_change_min = self.theta_rule(coff_list[:,:,:,5])
        # 1,2,6 不同视场改变量一致，也就是需要找出波动范围

        self.z1_ideal,self.z1_change_cons  =self.change_const(coff_list[:, :, :, 1])
        self.z2_ideal,self.z2_change_cons  =self.change_const(coff_list[:, :, :, 2])
        self.z6_ideal,self.z6_change_cons  =self.change_const(coff_list[:, :, :, 6])
        self.z7_ideal,self.z7_change_cons  =self.change_const(coff_list[:, :, :, 7])

        # z1267对角变化相等

        self.z1_change_max,self.z1_change_min = self.theta2_rule(coff_list[:,:,:,1])
        self.z2_change_max,self.z2_change_min = self.theta2_rule(coff_list[:,:,:,2])
        self.z6_change_max,self.z6_change_min = self.theta2_rule(coff_list[:,:,:,6])
        self.z7_change_max,self.z7_change_min = self.theta2_rule(coff_list[:,:,:,7])


        # 4,5相对视场求和，和理想视场基本一样,所以记录，哪个例子中的某个视场对改变量的最大值的和最小值，设置一个范围


        # 第8项项对视场相减，差值不变
        # 第8项以后普遍变化不大，可以不约束,或者仅给出一个范围即可
        self.z8_plus_max = coff_list[:, :, :, 8:].max(dim=0).values + coff_list[:, :, :, 8:].max(dim=0).values.abs() * 0.4
        self.z8_plus_min = coff_list[:, :, :, 8:].min(dim=0).values - coff_list[:, :, :, 8:].min(dim=0).values.abs()* 0.4
        self.z8_plus_ideal = coff_list[0, :, :, 8:]

        self.cof_max = coff_list.max(dim=0).values
        self.cof_min = coff_list.min(dim=0).values

        self.cof_max[:,:,8:] = self.z8_plus_max
        self.cof_min[:,:,8:] = self.z8_plus_min


        err_num = 0
        loss_list = torch.zeros((coff_list_test.shape[0])).cuda()
        for i in range(coff_list_test.shape[0]):
            _,loss_list[i] = self.cal_zernike_loss(coff_list_test[i],1,1)

            if loss_list[i]!=0:
                print(loss_list[i])
                err_num = err_num+1
        self.loss_list = loss_list
        print(torch.nonzero(loss_list))
        print(err_num)

    def cal_zernike_loss(self, coff, weight_cons=1, weight_tv=0.0000,weight_tv_extra = 1):
        f, c, coff_num = coff.shape
        loss_cons = 0*boundary_loss(coff[:, :, 1:8], self.cof_max[:, :, 1:8], self.cof_min[:, :, 1:8])
        field_per_dir = int(f ** 0.5)
        # 输入[field_num,c,coff]维度的泽尼克项系数
        # 计算每个系数的损失
        # 第一项：求和值基本不变
        z0 = coff[:, :, 0].sum(dim=0)

        # z0平滑项
        z0_squr = coff[:, :, 1:10].reshape(field_per_dir, field_per_dir, c, 9).permute(3, 2, 0, 1)
        gx, gy = cal_grad(z0_squr)

        # loss_tv_z0_45 = tv_loss_45(z0_squr)
        # loss_tv_z0 = ( tv_loss(z0_squr)* self.TV_loss_decay).sum()  + (tv_loss(gx).abs().mean() +tv_loss(gy).abs().mean())*10  #
        # dx,dy = tv_loss(z0_squr,sep=True)
        # tv_loss_x = torch.mean(torch.abs(dx), dim=(-2, -1))
        # tv_loss_y = torch.mean(torch.abs(dy), dim=(-2, -1))
        # dx_max = dx.reshape(9, c, -1).abs().max(dim=-1).values
        # dy_max = dy.reshape(9, c, -1).abs().max(dim=-1).values

        term = None
        tims= 1.2

        # if weight_tv_extra<1e-4:
        #     weight_tv_extra = 0

        loss_tv_z0 = 0#F.relu( tv_loss_x- tims*self.TV_loss_x).sum() +F.relu( tv_loss_y- tims*self.TV_loss_y).sum()\
                     # +( F.relu(tv_loss(gx[1:term]) - tims*self.tv_loss_2x[1:term]).sum() + F.relu(tv_loss(gy[1:term]) - tims*self.tv_loss_2y[1:term]).sum() ) \
                     # + F.relu(dx_max - self.diff_x_max).sum() +F.relu(dy_max - self.diff_y_max).sum()# + ( gx[1:term].abs().mean() + gy[1:term].abs().mean() )*weight_tv_extra

        # 求和数值不变的项
        loss_z3 = self.delta_sum0_loss(coff[:, :, 3],self.z3_max,self.z3_min)#boundary_loss(z3, self.z3_max, self.z3_min)

        try:
            loss_z10 = self.delta_sum0_loss(coff[:, :, 10],self.z10_max,self.z10_min)
            loss_z13 = self.delta_sum0_loss(coff[:, :, 13],self.z13_max,self.z13_min)
        except:
            loss_z10 = 0
            loss_z13 = 0

        # if z3.shape[-1]==3:
        #
        #     z3_diff_10 = z3_coff[:, 1] - z3_coff[:, 0]
        #     z3_10_change = z3_diff_10.max(dim=0).values - z3_diff_10.min(dim=0).values
        #     z3_diff_21 = z3_coff[:, 2] - z3_coff[:,1]
        #     z3_21_change = z3_diff_21.max(dim=0).values - z3_diff_21.min(dim=0).values
        #
        #     loss_z3_diff = F.relu(z3_21_change - self.z3_21_change_cons) + F.relu(z3_10_change - self.z3_10_change_cons)
        # else:
        #     loss_z3_diff = 0
        # loss_z3_diff = F.relu(z3[2]-z3[1]-self.z3_sum_wave21_max) + F.relu(self.z3_sum_wave21_min-z3[2]+z3[1]) + F.relu(z3[1]-z3[0]-self.z3_sum_wave10_max) + F.relu(self.z3_sum_wave10_min-z3[1]+z3[0])
        #z3不同波段的求和差值不能太大
        # 相对视场求和为0的项
        loss_z3_2 = self.theta_rule_loss(coff[:, :, 3],self.z3_ideal_sum,self.z3_change_max,self.z3_change_min)#boundary_loss(z3_2, self.z3_change_max, self.z3_change_min)
        # loss_z10_2 = self.theta_rule_loss(coff[:, :, 10],self.z10_ideal_sum,self.z10_change_max,self.z10_change_min)#boundary_loss(z3_2, self.z3_change_max, self.z3_change_min)
        # loss_z13_2 = self.theta_rule_loss(coff[:, :, 13],self.z13_ideal_sum,self.z13_change_max,self.z13_change_min)#boundary_loss(z3_2, self.z3_change_max, self.z3_change_min)

        loss_z3 = loss_z3 + loss_z3_2#+ loss_z3_diff

        loss_z10 = loss_z10 #+ loss_z10_2
        loss_z13 = loss_z13 #+ loss_z13_2

        # 系数改变量的最大最小值之差不能太大
        loss_z1 = self.change_const_loss(coff[:, :, 1] ,self.z1_ideal,self.z1_change_cons)
        loss_z2 = self.change_const_loss(coff[:, :, 2] ,self.z2_ideal,self.z2_change_cons)
        loss_z6 = self.change_const_loss(coff[:, :, 6] ,self.z6_ideal,self.z6_change_cons)
        loss_z7 = self.change_const_loss(coff[:, :, 7] ,self.z7_ideal,self.z7_change_cons)

        # 系数改变量相对视场之间的差不能差太大
        loss_z1_2 = self.theta2_rule_loss(coff[:, :, 1] ,self.z1_ideal,self.z1_change_max,self.z1_change_min)
        loss_z2_2 = self.theta2_rule_loss(coff[:, :, 2] ,self.z2_ideal,self.z2_change_max,self.z2_change_min)
        loss_z6_2 = self.theta2_rule_loss(coff[:, :, 6] ,self.z6_ideal,self.z6_change_max,self.z6_change_min)
        loss_z7_2 = self.theta2_rule_loss(coff[:, :, 7] ,self.z7_ideal,self.z7_change_max,self.z7_change_min)

        loss_z4= self.theta_rule_loss(coff[:, :, 4],self.z4_ideal_sum,self.z4_change_max,self.z4_change_min)
        loss_z5= self.theta_rule_loss(coff[:, :, 5],self.z5_ideal_sum,self.z5_change_max,self.z5_change_min)


        z8 = coff[:, :, 8:]
        loss_z8 = boundary_loss(z8, self.z8_plus_max, self.z8_plus_min)

        loss_sum = weight_cons * (
                      loss_z3  + loss_z4 + loss_z5 + loss_z8 + loss_cons + loss_z10 +loss_z13
                    ).sum()  + weight_cons * (loss_z1 + loss_z2 + loss_z6 + loss_z7).sum()+  weight_cons * (loss_z1_2 + loss_z2_2 +loss_z6_2 +loss_z7_2).sum() #
        loss_show =  weight_cons * (
                      loss_z3  + loss_z4 + loss_z5 + loss_z8 + loss_cons + loss_z10 +loss_z13
                    )  + weight_cons * (loss_z1 + loss_z2 + loss_z6 + loss_z7)+  weight_cons * (loss_z1_2 + loss_z2_2 +loss_z6_2 +loss_z7_2) #
        return loss_sum.sum(),loss_show.sum().data

    def coff_clamp(self, coff,op_mask):
        # coff = torch.where(coff[:, :, :] > self.cof_max[op_mask], self.cof_max[op_mask], coff)
        # coff = torch.where(coff[:, :, :] < self.cof_min[op_mask], self.cof_min[op_mask], coff)
        coff = torch.where(coff[:, :, :] > self.cof_max, self.cof_max, coff)
        coff = torch.where(coff[:, :, :] < self.cof_min, self.cof_min, coff)
        return coff


if __name__ == "__main__":
    radial_order = 4
    # 前置准备参数
    N = 40
    half_apture_max = (33.3 / 2 )#(40 / 2 * 0.05)
    target_efl = 100
    sample_delta = 35
    sensor_pixel = 0.005
    PSF_scale = 0.0349
    fre_psf_min = 0.0003
    wave_sys  = torch.tensor([[0.6563, 0.58756, 0.4861]]).unsqueeze(-1).unsqueeze(-1).cuda()
    wave_sys = wave_sys/1000
    # psf_r = process_opd('psf/psf_n_f_s0.mat', flip=False)


    n_PSF_sensor_pixel, D_for_PSF, PSF_sample_scale, sample_per_fov_psf ,opd_chazhi_times\
        = PSF_para_init(half_apture_max, target_efl, sample_delta, sensor_pixel, PSF_scale=PSF_scale,
                        fre_psf_min=fre_psf_min,wave_sys=wave_sys, chazhi_num=1)

    # opd_chazhi_times=1
    # 生成归一化网格坐标（假设相位数据在单位圆内）
    x = torch.linspace(-1, 1, sample_delta).cuda()
    y = torch.linspace(-1, 1, sample_delta).cuda()
    xv, yv = torch.meshgrid(x, y)
    # 初始化Zernike多项式
    cart = RZern(radial_order,device='cuda:0')
    cart.make_cart_grid(xv, yv)
    inter_opd_mask = maks_2D(sample_delta*opd_chazhi_times)

    # opd1 = process_opd('../data/c_rn_de_xyz_tilt_DG100/opd_n_f0.mat',1,cart.valid_mask)
    opd = process_opd('../data/cooke_50_wave_e/opd_n_f0.mat')

    # psf_f0 = torch.from_numpy(loadmat('../data/c_rn_de_xyz_tilt_DG100/psf_f0.mat')['tensor'])[0].cuda()
    # psf1 = torch.from_numpy(loadmat('../data/c_rn_de_xyz_tilt_DG100/psf1.mat')['tensor'])[0].cuda().flip(dims=[1])
    # opd_inte = torch.from_numpy(loadmat('../data/c_rn_de_xyz_tilt_DG100/opd_inte0.mat')['tensor'])[0].flip(dims=[1]).cuda()

    # opd = masked_grid_sample(opd,cart.valid_mask,(sample_delta*opd_chazhi_times,sample_delta*opd_chazhi_times))

    coefficients, errors = batch_zernike_fit(opd, cart)
    print(errors)
    f, c, h, w = opd.shape

    coff = cart.fit_cart_grid(opd.reshape(-1,sample_delta,sample_delta))

    coff = coff.contiguous().view(f,c,-1)
    # 泽尼克系数到PSF_sensor函数：
    # PSF_sensor = zernike2psf_sensor(coff,cart,half_apture_max,target_efl,sample_delta,sensor_pixel,PSF_scale,fre_psf_min)
    #
    PSF_sensor = zernike2psf_sensor(coff, cart, half_apture_max, sample_per_fov_psf, sample_delta, opd_chazhi_times, PSF_scale,n_PSF_sensor_pixel,PSF_sample_scale,inter_opd_mask,target_efl,wave_sys,
                       wave_num=-1, return_opd=False)

    # print((PSF_sensor - psf_r).abs().mean())


    # show_psf_fft(PSF[:,1:2],squr=True)
    # 保存结果（可选）
    # np.save(os.path.join(output_dir, f"PR_{i}.npy"), PR)