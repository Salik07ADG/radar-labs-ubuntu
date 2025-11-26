import numpy as np
import matplotlib.pyplot as plt
import os

def lab1_analysis():
    """Лабораторная работа 1: Анализ сигналов и шумов"""
    print("=== Lab 1: Signal and Noise Analysis (Ubuntu) ===")
    
    # Параметры сигнала
    N = 100
    x = np.linspace(0, 2*np.pi, N)
    
    # Генерация сигнала (3 гармоники)
    signal = 3*np.sin(4*x) + 3*np.sin(2*x) + 4*np.sin(5*x)
    
    # Генерация шума
    noise = np.random.normal(-10, 4, N)
    
    # Аддитивная смесь
    addition = signal + noise
    
    # Визуализация
    plt.figure(figsize=(12, 8))
    
    # График 1: Аддитивная смесь
    plt.subplot(2, 2, 1)
    plt.plot(x, addition, 'b', linewidth=1.5, label='Аддитивная смесь')
    plt.plot(x, signal, 'r--', linewidth=1, label='Чистый сигнал')
    plt.plot(x, noise, 'g:', linewidth=0.5, label='Шум', alpha=0.7)
    plt.grid(True)
    plt.legend()
    plt.xlabel('Время, усл.ед.')
    plt.ylabel('Амплитуда')
    plt.title('Аддитивная смесь сигнала и шума')
    
    # График 2: Спектральный анализ
    plt.subplot(2, 2, 2)
    spectrum = np.fft.fft(addition)
    freq = np.fft.fftfreq(N, d=(x[1]-x[0]))
    plt.stem(freq[:N//2], np.abs(spectrum[:N//2]), 'b', markerfmt=' ', basefmt='-b')
    plt.grid(True)
    plt.title('Амплитудный спектр сигнала')
    plt.xlabel('Частота, Гц')
    plt.ylabel('Амплитуда')
    
    # График 3: Мультипликативная смесь
    plt.subplot(2, 2, 3)
    multiplication = signal * noise
    plt.plot(x, multiplication, 'm', linewidth=1.5)
    plt.grid(True)
    plt.title('Мультипликативная смесь')
    plt.xlabel('Время, усл.ед.')
    plt.ylabel('Амплитуда')
    
    # График 4: Восстановление сигнала
    plt.subplot(2, 2, 4)
    restored = np.real(np.fft.ifft(spectrum))
    plt.plot(x, addition, 'b', label='Исходный с шумом', alpha=0.7)
    plt.plot(x, restored, 'r--', label='Восстановленный')
    plt.grid(True)
    plt.legend()
    plt.title('Сравнение сигналов')
    plt.xlabel('Время, усл.ед.')
    plt.ylabel('Амплитуда')
    
    plt.tight_layout()
    
    # Сохраняем в текущую папку
    plt.savefig('lab1_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Lab 1 completed successfully!")
    return signal, noise, addition, spectrum

if __name__ == "__main__":
    lab1_analysis()
