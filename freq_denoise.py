import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import os


class SpectralConv(nn.Module):
    def __init__(self, embedding_dim=384):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.image_complex_weight = nn.Parameter(torch.randn(1, self.embedding_dim // 2 + 1, 2, dtype=torch.float32))
        self.text_complex_weight = nn.Parameter(torch.randn(1, self.embedding_dim // 2 + 1, 2, dtype=torch.float32))
        self.fusion_complex_weight = nn.Parameter(torch.randn(1, self.embedding_dim // 2 + 1, 2, dtype=torch.float32))

    def spectrum_convolution(self, image_embeds, text_embeds):
        image_fft = torch.fft.rfft(image_embeds, dim=1, norm='ortho')
        text_fft = torch.fft.rfft(text_embeds, dim=1, norm='ortho')

        image_complex_weight = torch.view_as_complex(self.image_complex_weight)
        text_complex_weight = torch.view_as_complex(self.text_complex_weight)
        fusion_complex_weight = torch.view_as_complex(self.fusion_complex_weight)

        image_conv = torch.fft.irfft(image_fft * image_complex_weight, n=image_embeds.shape[1], dim=1, norm='ortho')
        text_conv = torch.fft.irfft(text_fft * text_complex_weight, n=text_embeds.shape[1], dim=1, norm='ortho')
        fusion_conv = torch.fft.irfft(text_fft * image_fft * fusion_complex_weight, n=text_embeds.shape[1], dim=1, norm='ortho')

        return image_conv, text_conv, fusion_conv


def add_gaussian_noise(image, mean=0, std=25):
    noise = torch.randn_like(image) * std + mean
    noisy_image = torch.clamp(image + noise, 0, 255)
    return noisy_image


def add_salt_pepper_noise(image, salt_prob=0.01, pepper_prob=0.01):
    """
    添加椒盐噪声（Salt & Pepper Noise）
    
    参数:
        image: 输入图像张量 (C, H, W)
        salt_prob: 白点（盐）概率，默认 0.01
        pepper_prob: 黑点（胡椒）概率，默认 0.01
    
    返回:
        noisy_image: 添加椒盐噪声后的图像
    """
    C, H, W = image.shape
    noisy_image = image.clone()
    
    # 生成随机噪声掩码
    noise = torch.rand(C, H, W)
    
    # 添加白点（盐）
    salt_mask = noise < (salt_prob / 2)
    noisy_image[salt_mask] = 255
    
    # 添加黑点（胡椒）
    pepper_mask = (noise >= (salt_prob / 2)) & (noise < (salt_prob / 2 + pepper_prob / 2))
    noisy_image[pepper_mask] = 0
    
    return noisy_image


def create_gaussian_lowpass_filter(h, w, cutoff_freq=30):
    y = np.arange(0, h) - h // 2
    x = np.arange(0, w) - w // 2
    X, Y = np.meshgrid(x, y)
    
    D = np.sqrt(X**2 + Y**2)
    filter_mask = np.exp(-(D**2) / (2 * (cutoff_freq**2)))
    filter_mask = torch.from_numpy(filter_mask).float()
    
    return filter_mask


def visualize_spectrum(fft_tensor, output_path, title=""):
    magnitude = torch.abs(fft_tensor)
    magnitude = torch.log1p(magnitude)
    
    magnitude_norm = (magnitude - magnitude.min()) / (magnitude.max() - magnitude.min() + 1e-8)
    magnitude_norm = (magnitude_norm * 255).byte()
    
    pil_image = tensor_to_pil(magnitude_norm.unsqueeze(0))
    pil_image.save(output_path)
    return magnitude_norm


def visualize_spectrum_combined(fft_list, output_path):
    avg_magnitude = torch.mean(torch.stack([torch.abs(f) for f in fft_list]), dim=0)
    magnitude_log = torch.log1p(avg_magnitude)
    magnitude_norm = (magnitude_log - magnitude_log.min()) / (magnitude_log.max() - magnitude_log.min() + 1e-8)
    magnitude_norm = (magnitude_norm * 255).byte().unsqueeze(0)
    
    tensor_to_pil(magnitude_norm).save(output_path)


def visualize_filter_mask(filter_mask, output_path):
    mask_vis = (filter_mask * 255).byte().unsqueeze(0)
    tensor_to_pil(mask_vis).save(output_path)


def visualize_spectrum_diff(fft_before_list, fft_after_list, output_path):
    diff_list = []
    for fb, fa in zip(fft_before_list, fft_after_list):
        diff = torch.abs(fb - fa)
        diff_list.append(diff)
    
    avg_diff = torch.mean(torch.stack(diff_list), dim=0)
    diff_log = torch.log1p(avg_diff)
    diff_norm = (diff_log - diff_log.min()) / (diff_log.max() - diff_log.min() + 1e-8)
    diff_norm = (diff_norm * 255).byte().unsqueeze(0)
    
    tensor_to_pil(diff_norm).save(output_path)


class ImageSpectralDenoiser(nn.Module):
    def __init__(self, cutoff_freq=30):
        super().__init__()
        self.cutoff_freq = cutoff_freq
    
    def forward(self, noisy_image, return_spectrum=False):
        C, H, W = noisy_image.shape
        
        filter_mask = create_gaussian_lowpass_filter(H, W, self.cutoff_freq)
        filter_mask = filter_mask.to(noisy_image.device)
        
        if return_spectrum:
            fft_before_list = []
            fft_after_list = []
        
        denoised_channels = []
        for c in range(C):
            channel = noisy_image[c]
            
            fft_shifted = torch.fft.fftshift(torch.fft.fft2(channel))
            
            if return_spectrum:
                fft_before_list.append(fft_shifted)
            
            filtered = fft_shifted * filter_mask
            
            if return_spectrum:
                fft_after_list.append(filtered)
            
            ifft_result = torch.fft.ifft2(torch.fft.ifftshift(filtered))
            denoised_channel = torch.real(ifft_result)
            
            denoised_channels.append(denoised_channel)
        
        denoised_image = torch.stack(denoised_channels, dim=0)
        denoised_image = torch.clamp(denoised_image, 0, 255)
        
        if return_spectrum:
            return denoised_image, fft_before_list, fft_after_list, filter_mask
        else:
            return denoised_image


def tensor_to_pil(tensor):
    tensor = tensor.byte().cpu()
    if tensor.shape[0] == 3:
        return Image.fromarray(tensor.permute(1, 2, 0).numpy(), mode='RGB')
    else:
        return Image.fromarray(tensor.squeeze(0).numpy(), mode='L')


def pil_to_tensor(pil_image):
    if pil_image.mode == 'RGB':
        tensor = torch.from_numpy(np.array(pil_image)).permute(2, 0, 1).float()
    else:
        tensor = torch.from_numpy(np.array(pil_image)).unsqueeze(0).float()
    return tensor


def calculate_psnr(original, denoised):
    mse = torch.mean((original - denoised) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 20 * torch.log10(255.0 / torch.sqrt(mse))
    return psnr.item()


def demo_image_denoising_with_spectrum(input_path, output_dir=None, 
                                        noise_std=25, cutoff_freq=30, 
                                        save_all=True):
    if output_dir is None:
        output_dir = os.path.dirname(input_path)
    
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print(f"加载图像: {input_path}")
    original_pil = Image.open(input_path).convert('RGB')
    original_tensor = pil_to_tensor(original_pil)
    
    print(f"添加高斯噪声 (std={noise_std})")
    noisy_tensor = add_gaussian_noise(original_tensor, std=noise_std)
    
    print(f"应用频域低通滤波 (cutoff_freq={cutoff_freq})")
    denoiser = ImageSpectralDenoiser(cutoff_freq=cutoff_freq)
    denoised_tensor, fft_before_list, fft_after_list, filter_mask = denoiser(
        noisy_tensor, return_spectrum=True
    )
    
    if save_all:
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        
        original_path = os.path.join(output_dir, f"{base_name}_original.png")
        print(f"保存原始图像: {original_path}")
        tensor_to_pil(original_tensor).save(original_path)
        
        noisy_path = os.path.join(output_dir, f"{base_name}_noisy_std{noise_std}.png")
        print(f"保存带噪声图像: {noisy_path}")
        tensor_to_pil(noisy_tensor).save(noisy_path)
        
        denoised_path = os.path.join(output_dir, f"{base_name}_denoised_cutoff{cutoff_freq}.png")
        print(f"保存去噪后图像: {denoised_path}")
        tensor_to_pil(denoised_tensor).save(denoised_path)
        
        spectrum_noisy_path = os.path.join(output_dir, f"{base_name}_spectrum_noisy.png")
        print(f"保存噪声图像频谱: {spectrum_noisy_path}")
        visualize_spectrum_combined(fft_before_list, spectrum_noisy_path)
        
        spectrum_denoised_path = os.path.join(output_dir, f"{base_name}_spectrum_denoised.png")
        print(f"保存去噪后频谱: {spectrum_denoised_path}")
        visualize_spectrum_combined(fft_after_list, spectrum_denoised_path)
        
        spectrum_filter_path = os.path.join(output_dir, f"{base_name}_spectrum_filter.png")
        print(f"保存滤波器掩码: {spectrum_filter_path}")
        visualize_filter_mask(filter_mask, spectrum_filter_path)
        
        spectrum_diff_path = os.path.join(output_dir, f"{base_name}_spectrum_diff.png")
        print(f"保存频域差值: {spectrum_diff_path}")
        visualize_spectrum_diff(fft_before_list, fft_after_list, spectrum_diff_path)
        
        psnr = calculate_psnr(original_tensor, denoised_tensor)
        print(f"去噪结果 PSNR: {psnr:.2f} dB")
    
    print("去噪验证完成！")
    return denoised_tensor


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='图像频域去噪验证')
    parser.add_argument('--input', type=str, default='test_image.jpg', help='输入图像路径')
    parser.add_argument('--output_dir', type=str, default=None, help='输出目录')
    parser.add_argument('--noise_std', type=float, default=25, help='噪声标准差')
    parser.add_argument('--cutoff_freq', type=float, default=30, help='低通滤波器截止频率')
    
    args = parser.parse_args()
    
    demo_image_denoising_with_spectrum(
        input_path=args.input,
        output_dir=args.output_dir,
        noise_std=args.noise_std,
        cutoff_freq=args.cutoff_freq,
        save_all=True
    )
