import numpy as np
import sys
import random
import pygame
import flappy_bird_utils
import pygame.surfarray as surfarray
from pygame.locals import *
from itertools import cycle

# ===== Cấu hình game =====
FPS = 30
SCREENWIDTH  = 288
SCREENHEIGHT = 512

pygame.init()
FPSCLOCK = pygame.time.Clock()
SCREEN = pygame.display.set_mode((SCREENWIDTH, SCREENHEIGHT))
pygame.display.set_caption('Flappy Bird')

# Load assets
IMAGES, SOUNDS, HITMASKS = flappy_bird_utils.load()

PIPEGAPSIZE = 100               # khoảng cách giữa 2 ống
BASEY = int(SCREENHEIGHT * 0.79)

PLAYER_WIDTH  = IMAGES['player'][0].get_width()
PLAYER_HEIGHT = IMAGES['player'][0].get_height()
PIPE_WIDTH    = IMAGES['pipe'][0].get_width()
PIPE_HEIGHT   = IMAGES['pipe'][0].get_height()
BACKGROUND_WIDTH = IMAGES['background'].get_width()

PLAYER_INDEX_GEN = cycle([0, 1, 2, 1])  # vòng lặp animation chim


# ====== HÀM TIỆN ÍCH NGOÀI CLASS ======
def getRandomPipe():
    """
    Tạo 1 cặp ống ngẫu nhiên (trên, dưới).
    Trả về list: [upper_pipe_dict, lower_pipe_dict]
    """
    gapYs = [20, 30, 40, 50, 60, 70, 80, 90]
    gapY = random.choice(gapYs)
    gapY += int(BASEY * 0.2)           # dịch khoảng trống xuống một chút
    pipeX = SCREENWIDTH + 10
    return [
        {'x': pipeX, 'y': gapY - PIPE_HEIGHT},   # ống trên
        {'x': pipeX, 'y': gapY + PIPEGAPSIZE},   # ống dưới
    ]


def showScore(score):
    """Vẽ điểm số ở giữa phía trên màn hình."""
    scoreDigits = [int(x) for x in str(score)]
    totalWidth = sum(IMAGES['numbers'][d].get_width() for d in scoreDigits)
    Xoffset = (SCREENWIDTH - totalWidth) / 2
    for d in scoreDigits:
        SCREEN.blit(IMAGES['numbers'][d], (Xoffset, SCREENHEIGHT * 0.1))
        Xoffset += IMAGES['numbers'][d].get_width()


def pixelCollision(rect1, rect2, hitmask1, hitmask2):
    """Va chạm theo pixel giữa 2 rect dựa vào hitmask."""
    rect = rect1.clip(rect2)
    if rect.width == 0 or rect.height == 0:
        return False
    x1, y1 = rect.x - rect1.x, rect.y - rect1.y
    x2, y2 = rect.x - rect2.x, rect.y - rect2.y

    for x in range(rect.width):
        for y in range(rect.height):
            if hitmask1[x1 + x][y1 + y] and hitmask2[x2 + x][y2 + y]:
                return True
    return False


def checkCrash(player, upperPipes, lowerPipes):
    """
    Kiểm tra chim va chạm base hoặc ống.
    player = {'x','y','index'}; return True nếu va chạm.
    """
    pi = player['index']
    player['w'] = IMAGES['player'][0].get_width()
    player['h'] = IMAGES['player'][0].get_height()

    # chạm đất
    if player['y'] + player['h'] >= BASEY - 1:
        return True

    # rect chim
    playerRect = pygame.Rect(player['x'], player['y'], player['w'], player['h'])
    pHitMask = HITMASKS['player'][pi]

    for uPipe, lPipe in zip(upperPipes, lowerPipes):
        uRect = pygame.Rect(uPipe['x'], uPipe['y'], PIPE_WIDTH, PIPE_HEIGHT)
        lRect = pygame.Rect(lPipe['x'], lPipe['y'], PIPE_WIDTH, PIPE_HEIGHT)

        uMask = HITMASKS['pipe'][0]
        lMask = HITMASKS['pipe'][1]

        if pixelCollision(playerRect, uRect, pHitMask, uMask) or \
           pixelCollision(playerRect, lRect, pHitMask, lMask):
            return True

    return False


# ====== MÔI TRƯỜNG GAME ======
class GameState:
    def __init__(self):
        self.score = self.playerIndex = self.loopIter = 0
        self.playerx = int(SCREENWIDTH * 0.2)
        self.playery = int((SCREENHEIGHT - PLAYER_HEIGHT) / 2)

        self.basex = 0
        # base cuộn theo nền (nền cố định)
        self.baseShift = IMAGES['base'].get_width() - BACKGROUND_WIDTH

        # tạo 2 cặp ống ban đầu
        newPipe1 = getRandomPipe()
        newPipe2 = getRandomPipe()
        self.upperPipes = [
            {'x': SCREENWIDTH,                  'y': newPipe1[0]['y']},
            {'x': SCREENWIDTH + (SCREENWIDTH/2),'y': newPipe2[0]['y']},
        ]
        self.lowerPipes = [
            {'x': SCREENWIDTH,                  'y': newPipe1[1]['y']},
            {'x': SCREENWIDTH + (SCREENWIDTH/2),'y': newPipe2[1]['y']},
        ]

        # động học chim/ống
        self.pipeVelX      = -4
        self.playerVelY    =  0     # vận tốc Y hiện tại
        self.playerMaxVelY =  10    # rơi nhanh tối đa
        self.playerMinVelY = -8     # bay lên tối đa
        self.playerAccY    =  1     # trọng lực
        self.playerFlapAcc = -9     # xung khi flap
        self.playerFlapped = False

    def frame_step(self, input_actions):
        pygame.event.pump()

        reward = 0.1
        terminal = False

        if sum(input_actions) != 1:
            raise ValueError('Multiple input actions!')

        # hành động: 0 = do-nothing, 1 = flap
        if input_actions[1] == 1:
            if self.playery > -2 * PLAYER_HEIGHT:
                self.playerVelY = self.playerFlapAcc
                self.playerFlapped = True
                # SOUNDS['wing'].play()

        # tính điểm khi qua ống
        playerMidPos = self.playerx + PLAYER_WIDTH / 2
        for pipe in self.upperPipes:
            pipeMidPos = pipe['x'] + PIPE_WIDTH / 2
            if pipeMidPos <= playerMidPos < pipeMidPos + 4:
                self.score += 1
                reward = 1
                # SOUNDS['point'].play()

        # animation chim + base cuộn
        if (self.loopIter + 1) % 3 == 0:
            self.playerIndex = next(PLAYER_INDEX_GEN)
        self.loopIter = (self.loopIter + 1) % 30
        self.basex = -((-self.basex + 100) % self.baseShift)

        # cập nhật vận tốc/ vị trí chim
        if self.playerVelY < self.playerMaxVelY and not self.playerFlapped:
            self.playerVelY += self.playerAccY
        if self.playerFlapped:
            self.playerFlapped = False
        self.playery += min(self.playerVelY, BASEY - self.playery - PLAYER_HEIGHT)
        if self.playery < 0:
            self.playery = 0

        # di chuyển ống sang trái
        for uPipe, lPipe in zip(self.upperPipes, self.lowerPipes):
            uPipe['x'] += self.pipeVelX
            lPipe['x'] += self.pipeVelX

        # thêm ống mới khi ống đầu sắp chạm mép trái
        if 0 < self.upperPipes[0]['x'] < 5:
            newPipe = getRandomPipe()
            self.upperPipes.append(newPipe[0])
            self.lowerPipes.append(newPipe[1])

        # xoá ống đã ra khỏi màn hình
        if self.upperPipes[0]['x'] < -PIPE_WIDTH:
            self.upperPipes.pop(0)
            self.lowerPipes.pop(0)

        # kiểm tra va chạm
        isCrash = checkCrash(
            {'x': self.playerx, 'y': self.playery, 'index': self.playerIndex},
            self.upperPipes, self.lowerPipes
        )
        if isCrash:
            terminal = True
            reward = -1
            # SOUNDS['hit']; SOUNDS['die']
            self.__init__()  # reset môi trường

        # ===== Vẽ frame =====
        SCREEN.blit(IMAGES['background'], (0, 0))         # nền cố định
        for uPipe, lPipe in zip(self.upperPipes, self.lowerPipes):
            SCREEN.blit(IMAGES['pipe'][0], (uPipe['x'], uPipe['y']))  # pipe trên
            SCREEN.blit(IMAGES['pipe'][1], (lPipe['x'], lPipe['y']))  # pipe dưới

        SCREEN.blit(IMAGES['base'], (self.basex, BASEY))              # base cuộn
        #showScore(self.score)  # nếu muốn hiển thị điểm
        SCREEN.blit(IMAGES['player'][self.playerIndex], (self.playerx, self.playery))

        image_data = surfarray.array3d(pygame.display.get_surface())
        pygame.display.update()
        FPSCLOCK.tick(FPS)

        return image_data, reward, terminal
