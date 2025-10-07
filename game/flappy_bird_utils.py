import pygame
import os

def load():
    """
    Load tất cả assets (ảnh, âm thanh, hitmask) cho Flappy Bird.
    Trả về:
        IMAGES, SOUNDS, HITMASKS
    """
    IMAGES, SOUNDS, HITMASKS = {}, {}, {}

    # === Load background ===
    IMAGES['background'] = pygame.image.load(
        os.path.join('assets', 'sprites', 'background-black.png')
    ).convert_alpha()

    # === Load base (mặt đất) ===
    IMAGES['base'] = pygame.image.load(
        os.path.join('assets', 'sprites', 'base.png')
    ).convert_alpha()

    # === Load chim (3 trạng thái cánh) ===
    IMAGES['player'] = (
        pygame.image.load(os.path.join('assets', 'sprites', 'redbird-upflap.png')).convert_alpha(),
        pygame.image.load(os.path.join('assets', 'sprites', 'redbird-midflap.png')).convert_alpha(),
        pygame.image.load(os.path.join('assets', 'sprites', 'redbird-downflap.png')).convert_alpha()
    )

    # === Load pipe (cả lật ngược) ===
    pipe_img = pygame.image.load(
        os.path.join('assets', 'sprites', 'pipe-green.png')
    ).convert_alpha()
    IMAGES['pipe'] = (
        pygame.transform.flip(pipe_img, False, True),  # pipe trên
        pipe_img  # pipe dưới
    )

    # === Load số (0-9) để hiển thị điểm ===
    IMAGES['numbers'] = [
        pygame.image.load(os.path.join('assets', 'sprites', f'{i}.png')).convert_alpha()
        for i in range(10)
    ]

    # === Âm thanh (tùy máy có support mixer hay không) ===
    try:
        SOUNDS['die']   = pygame.mixer.Sound(os.path.join('assets', 'audio', 'die.wav'))
        SOUNDS['hit']   = pygame.mixer.Sound(os.path.join('assets', 'audio', 'hit.wav'))
        SOUNDS['point'] = pygame.mixer.Sound(os.path.join('assets', 'audio', 'point.wav'))
        SOUNDS['swoosh'] = pygame.mixer.Sound(os.path.join('assets', 'audio', 'swoosh.wav'))
        SOUNDS['wing']  = pygame.mixer.Sound(os.path.join('assets', 'audio', 'wing.wav'))
    except:
        print("⚠️ Warning: Không load được âm thanh (pygame.mixer chưa init hoặc thiếu file).")

    # === Tạo hitmask cho va chạm pixel ===
    HITMASKS['pipe'] = (
        getHitmask(IMAGES['pipe'][0]),
        getHitmask(IMAGES['pipe'][1]),
    )
    HITMASKS['player'] = tuple(getHitmask(img) for img in IMAGES['player'])

    return IMAGES, SOUNDS, HITMASKS


def getHitmask(image):
    """Tạo hitmask (mảng bool) từ surface image"""
    mask = []
    for x in range(image.get_width()):
        mask.append([])
        for y in range(image.get_height()):
            mask[x].append(bool(image.get_at((x, y))[3]))  # kiểm tra alpha pixel
    return mask
