import numpy as np
import matplotlib.pyplot as plt
import os

def lab2_analysis():
    """Лабораторная работа 2: Спектральный анализ и фильтрация"""
    print("=== Lab 2: Spectral Analysis and Filtering (Ubuntu) ===")
    
    # Параметры сигнала
    N = 256
    t = np.linspace(0, 1, N, endpoint=False)
    f1, f2 = 20, 25  # Частоты сигналов [Гц]
    signal = np.sin(2*np.pi*f1*t) + 2*np.sin(2*np.pi*f2*t)

    # Генерация шума с SNR = 10 дБ
    SNR_db = 10
    signal_power = np.mean(signal**2)
    noise_power = signal_power / (10 ** (SNR_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), N)
    noisy_signal = signal + noise

    # Визуализация
    plt.figure(figsize=(12, 8))
    
    # График 1: Временные реализации
    plt.subplot(2, 2, 1)
    plt.plot(t, signal, 'b', label='Чистый сигнал (20 Гц + 25 Гц)')
    plt.plot(t, noisy_signal, 'r', alpha=0.7, label=f'Сигнал + шум (SNR={SNR_db} дБ)')
    plt.grid(True)
    plt.legend()
    plt.xlabel('Время, с')
    plt.ylabel('Амплитуда')
    plt.title('Временные реализации сигналов')

    # График 2: Спектральный анализ
    plt.subplot(2, 2, 2)
    M = 4 * N
    spectrum = np.fft.fft(noisy_signal, M) / N
    freq = np.fft.fftfreq(M, d=1/N)
    plt.plot(freq[:M//2], np.abs(spectrum[:M//2]))
    plt.grid(True)
    plt.title('Амплитудный спектр сигнала с шумом')
    plt.xlabel('Частота, Гц')
    plt.ylabel('Амплитуда')

    # График 3: Фильтрация
    plt.subplot(2, 2, 3)
    f_center, bandwidth = 20, 10
    a4h = np.where((np.abs(freq) > f_center - bandwidth/2) & 
                  (np.abs(freq) < f_center + bandwidth/2), 1, 0)
    plt.plot(freq[:M//2], np.abs(spectrum[:M//2]), label='Спектр сигнала+шума')
    plt.plot(freq[:M//2], a4h[:M//2], 'r--', linewidth=2, label='АЧХ фильтра (20±5 Гц)')
    plt.grid(True)
    plt.legend()
    plt.title('Спектр и АЧХ фильтра')
    plt.xlabel('Частота, Гц')
    plt.ylabel('Амплитуда')

    # График 4: Результаты фильтрации
    plt.subplot(2, 2, 4)
    filtered_spectrum = spectrum * a4h
    filtered_signal = np.fft.ifft(filtered_spectrum * N).real[:N]
    plt.plot(t, noisy_signal, 'r', alpha=0.3, label='Сигнал + шум')
    plt.plot(t, filtered_signal, 'b', label='После фильтрации (20 Гц)')
    plt.grid(True)
    plt.legend()
    plt.title('Сравнение до и после фильтрации')
    plt.xlabel('Время, с')
    plt.ylabel('Амплитуда')

    plt.tight_layout()
    
    # Исправленный путь
    plt.savefig('lab2_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Lab 2 completed successfully!")
    return signal, noisy_signal, filtered_signal

if __name__ == "__main__":
    lab2_analysis()
