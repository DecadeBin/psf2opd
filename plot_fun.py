import matplotlib.pyplot as plt

from zern_torch import *

torch.set_default_dtype(torch.float64)

def plot_wavefront(tensor,save_path = '',title = ''):
    """
    绘制给定 [N, N] 维度的 tensor 的三维波面图。

    参数:
    tensor (numpy.ndarray): 要绘制的二维张量。
    """
    if not isinstance(tensor, np.ndarray) or tensor.ndim != 2:
        raise ValueError("输入必须是一个二维的 numpy 数组")

    N = tensor.shape[0]
    X = np.arange(N)
    Y = np.arange(N)
    X, Y = np.meshgrid(X, Y)
    Z = tensor

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X, Y, Z, cmap='viridis')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.title(title)
    # plt.show()
    plt.savefig('../fig/thesis_coff_show/'+save_path+'.png')

def plot_heatmap(tensor,save_path = '',title = '',plot_corner=True,fontsize=25):
    """
    绘制给定 [N, N] 维度的 tensor 的二维热力图，并标注四个角的数值和显示热力图的数值图例。

    参数:
    tensor (numpy.ndarray): 要绘制的二维张量。
    """
    if not isinstance(tensor, np.ndarray) or tensor.ndim != 2:
        raise ValueError("输入必须是一个二维的 numpy 数组")
    tensor = tensor * 1e4
    fig, ax = plt.subplots()
    cax = ax.matshow(tensor, cmap='viridis')

    # 添加颜色条
    cbar = fig.colorbar(cax)
    ftsz = 30

    cbar.set_label('Value(1e-4)',fontsize = 15)
    cbar.ax.tick_params(labelsize=15)  # 设置刻度标签字体大小

    # 获取张量的尺寸
    N = tensor.shape[0]
    # 标注四个角的数值
    if plot_corner==True:
        ax.text(-1, -1, f'{tensor[0, 0]:.2f}', va='center', ha='center', color='black', fontsize=ftsz)
        ax.text(N, -1, f'{tensor[0, N-1]:.2f}', va='center', ha='center', color='black', fontsize=ftsz)
        ax.text(0, N, f'{tensor[N-1, 0]:.2f}', va='center', ha='center', color='black', fontsize=ftsz)
        ax.text(N, N, f'{tensor[N-1, N-1]:.2f}', va='center', ha='center', color='black', fontsize=ftsz)
    plt.gca().axes.get_xaxis().set_visible(False)
    plt.gca().axes.get_yaxis().set_visible(False)
    # if plot_corner==True:
    #     pad = 30
    # else:
    #     pad = 0
    plt.title(title,fontsize = fontsize,fontweight='bold', loc='center', pad=30)
    plt.tight_layout()

    plt.savefig('../fig/thesis_coff_show/'+save_path+'.png')


def plot_coff_fig(coff_list):
    coff_diff = coff_list - coff_list[:1]
    num_field = coff_diff.shape[1]
    n = int(num_field**0.5)
    center = num_field//2
    for z in range(8):
        for num in range(5):
            if num==0:

                coff_data = coff_list[num,:,0,z].reshape(n,n).cpu().numpy()
            else:
                coff_data = coff_diff[num,:,0,z].reshape(n,n).cpu().numpy()
            if num == 0:
                title ='Z' + str(z)  + ' ideal'
            else:
                title ='δZ' + str(z)  +  ' sample' + str(num)
            plot_heatmap(coff_data,save_path=str(z)+'_'+str(num),title=title)
        plot_heatmap(coff_list[:num_field,:,0,z].cpu().numpy(),save_path='Z' + str(z),title='Z' + str(z) +' All sample',plot_corner=False)
        plot_heatmap(coff_diff[:num_field,:,0,z].cpu().numpy(),save_path='Diff Z' + str(z),title='δZ' + str(z) +' All sample',plot_corner=False)
        if z==4 or z==5:
            data = (coff_list[:center, :center, 0, z] + torch.flip(coff_list[:center, center + 1:, 0, z], dims=[1]))
            plot_heatmap(data.cpu().numpy()  , save_path='Z' + str(z)+' sum',
                         title='Symmetrical field Z' + str(z) + 'sum, All sample', plot_corner=False,fontsize = 20)
            data_diff = (coff_diff[:center, :center, 0, z] + torch.flip(coff_diff[:center, center + 1:, 0, z], dims=[1]))
            plot_heatmap(data_diff.cpu().numpy()  , save_path='Diff Z' + str(z)+' sum',
                         title='Symmetrical field δZ' + str(z) + 'sum, All sample', plot_corner=False,fontsize = 20)
    print(1)

def plot9(tensor, save_path, reshape=True):
    # 确保输入是torch.Tensor类型
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("Input must be a torch.Tensor")
    if reshape == True:
        # 获取张量的维度
        N = int(np.sqrt(tensor.shape[0]))
        if N * N != tensor.shape[0]:
            raise ValueError("The first dimension of the tensor must be a perfect square")

        # 将张量变形为[N, N, 9]
        tensor = tensor.reshape(N, N, 9)
    else:
        pass

    # 创建一个画布，大小为3x3的子图
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))

    # 遍历每个子图并绘制对应的图像
    for i in range(3):
        for j in range(3):
            index = i * 3 + j
            image = tensor[:, :, index].data.cpu().numpy()
            axes[i, j].imshow(image, cmap='gray')
            axes[i, j].axis('off')  # 关闭坐标轴

    # 调整子图之间的间距
    plt.subplots_adjust(wspace=0.1, hspace=0.1)

    # 保存图像到指定路径
    plt.savefig(save_path)
    plt.close()



def show_psf_fft(PSF_imaging,squr=False,showfre=False,save = False,save_path = None):
    # 输入为[169,c,h,h】维度的输入
    img_size = PSF_imaging.shape[-1]*5
    im = torch.zeros((PSF_imaging.shape[0], PSF_imaging.shape[1], img_size, img_size))
    im[:, :, :PSF_imaging.shape[-1], :PSF_imaging.shape[-1]] = PSF_imaging
    if showfre==True:
        fre = torch.log(1 + torch.abs(torch.fft.fftshift(torch.fft.fft2(im))))
    else:
        fre = PSF_imaging
    if squr==True:
        col = int(PSF_imaging.shape[0]**0.5)
        row = col
    else:
        col = PSF_imaging.shape[0]
        row = 1
    fre = fre.detach().cpu()
    fig, axs = plt.subplots(col, row, figsize=(row * 3, col * 3))
    for c in range(col):
        if row==1:
            axs[c].imshow(fre[c, 0])
            axs[c].axis('off')  # 关闭坐标轴
        else:
            for r in range(row):
                axs[c, r].imshow(fre[row * c + r, 0])
                axs[c, r].axis('off')  # 关闭坐标轴
    if save==True:
        plt.savefig(save_path)
    else:
        plt.show()











