
from __future__ import print_function  # Hỗ trợ Python 2/3
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Giảm log TensorFlow

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()  # Dùng TensorFlow 1.x trong môi trường TF2.x

import cv2
import numpy as np
import sys
import random
from collections import deque
from tensorflow.python.client import device_lib
import argparse

# ===================== IMPORT GAME =====================
sys.path.append("game/")  # Thêm thư mục game vào PATH
import wrapped_flappy_bird as game

# ===================== HYPERPARAMETERS =====================
GAME = 'bird'
ACTIONS = 2  # 2 hành động: 0 = không nhảy, 1 = nhảy
GAMMA = 0.99  # Hệ số chiết khấu reward tương lai
OBSERVE = 10000.  # Số bước quan sát trước khi huấn luyện
EXPLORE = 2000000.  # Tổng số bước huấn luyện
FINAL_EPSILON = 0.0001  # Giá trị epsilon nhỏ nhất
INITIAL_EPSILON = 0.1  # Giá trị epsilon ban đầu
REPLAY_MEMORY = 50000  # Kích thước bộ nhớ Replay
BATCH = 32  # Số mẫu mỗi lần train
FRAME_PER_ACTION = 1  # Mỗi frame tương ứng 1 hành động

# ===================== HÀM KHỞI TẠO BIẾN MẠNG CNN =====================
def weight_variable(shape):
    """Khởi tạo trọng số với phân phối chuẩn lệch nhỏ"""
    initial = tf.truncated_normal(shape, stddev=0.01)
    return tf.Variable(initial)

def bias_variable(shape):
    """Khởi tạo bias với giá trị nhỏ"""
    initial = tf.constant(0.01, shape=shape)
    return tf.Variable(initial)

def conv2d(x, W, stride):
    """Tích chập 2D"""
    return tf.nn.conv2d(x, W, strides=[1, stride, stride, 1], padding="SAME")

def max_pool_2x2(x):
    """Lấy giá trị lớn nhất trong vùng 2x2"""
    return tf.nn.max_pool(x, ksize=[1, 2, 2, 1],
                          strides=[1, 2, 2, 1], padding="SAME")

# ===================== TẠO MẠNG CNN =====================
def createNetwork():
    # --- Khởi tạo trọng số và bias cho các lớp ---
    W_conv1 = weight_variable([8, 8, 4, 32]); b_conv1 = bias_variable([32])
    W_conv2 = weight_variable([4, 4, 32, 64]); b_conv2 = bias_variable([64])
    W_conv3 = weight_variable([3, 3, 64, 64]); b_conv3 = bias_variable([64])

    # --- Fully Connected ---
    W_fc1 = weight_variable([1600, 512]); b_fc1 = bias_variable([512])
    W_fc2 = weight_variable([512, ACTIONS]); b_fc2 = bias_variable([ACTIONS])

    # --- Input ---
    s = tf.placeholder(tf.float32, [None, 80, 80, 4])

    # --- Forward Propagation ---
    h_conv1 = tf.nn.relu(conv2d(s, W_conv1, 4) + b_conv1)  # Trích xuất cạnh, ống, chim
    h_pool1 = max_pool_2x2(h_conv1)  # Giảm kích thước không gian, giữ đặc trưng chính
    h_conv2 = tf.nn.relu(conv2d(h_pool1, W_conv2, 2) + b_conv2)  # Học đặc trưng phức tạp hơn
    h_conv3 = tf.nn.relu(conv2d(h_conv2, W_conv3, 1) + b_conv3)  # Học mối quan hệ chi tiết
    h_conv3_flat = tf.reshape(h_conv3, [-1, 1600])
    h_fc1 = tf.nn.relu(tf.matmul(h_conv3_flat, W_fc1) + b_fc1)  # Lớp FC ẩn
    readout = tf.matmul(h_fc1, W_fc2) + b_fc2  # Output: Q(s,a) cho 2 hành động
    return s, readout, h_fc1

# ===================== HÀM HUẤN LUYỆN MẠNG DQN =====================
def trainNetwork(s, readout, h_fc1, sess):
    log_dir = "logs_" + GAME
    save_dir = "saved_networks"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    # Placeholder cho training
    a = tf.placeholder(tf.float32, [None, ACTIONS])  # Hành động
    y = tf.placeholder(tf.float32, [None])  # Giá trị mục tiêu

    readout_action = tf.reduce_sum(readout * a, axis=1) # Q-value mà mạng dự đoán cho cả 2 hành động [Q(s,0), Q(s,1)] nhân với a để quyết định đã chọn thực tế 
    cost = tf.reduce_mean(tf.square(y - readout_action)) # sai số giữa giá trị dự đoán và giá trị thực tế
    train_step = tf.train.AdamOptimizer(1e-6).minimize(cost)# cập nhật trọng số để giảm sai số 

    # Replay Memory
    D = deque()

    # Khởi tạo game
    game_state = game.GameState()

    # Trạng thái đầu tiên
    do_nothing = np.zeros(ACTIONS); do_nothing[0] = 1
    x_t, _, _ = game_state.frame_step(do_nothing)
    x_t = cv2.cvtColor(cv2.resize(x_t, (80, 80)), cv2.COLOR_BGR2GRAY)
    _, x_t = cv2.threshold(x_t, 1, 255, cv2.THRESH_BINARY)
    s_t = np.stack((x_t, x_t, x_t, x_t), axis=2)

    # Saver & Init
    saver = tf.train.Saver()
    sess.run(tf.global_variables_initializer())

    # Load checkpoint (nếu có)
    latest_checkpoint = tf.train.latest_checkpoint(save_dir)
    if latest_checkpoint:
        saver.restore(sess, latest_checkpoint)
        print("✅ Loaded checkpoint:", latest_checkpoint)
        t = int(latest_checkpoint.split('-')[-1])
    else:
        print("🚀 Training from scratch...")
        t = 0

    epsilon = INITIAL_EPSILON
    print("🖥️ Devices:", device_lib.list_local_devices())

    # ===================== VÒNG LẶP HUẤN LUYỆN =====================
    while True:
        # Dự đoán Q(s,a)
        readout_t = sess.run(readout, feed_dict={s: [s_t]})[0]

        # Chọn hành động
        a_t = np.zeros([ACTIONS])
        if t % FRAME_PER_ACTION == 0:
            if random.random() <= epsilon:# Với xác suất epsilon, chọn ngẫu nhiên để khám phá.
                action_index = random.randrange(ACTIONS)# Ngược lại, chọn hành động có Q lớn nhất để khai thác.
            else:
                action_index = np.argmax(readout_t)
            a_t[action_index] = 1
        else:
            a_t[0] = 1

        # Giảm epsilon theo thời gian
        if epsilon > FINAL_EPSILON and t > OBSERVE:# giảm dần khi agent học được nhiều hơn, chuyển từ học ngẫu nhiên → hành động tối ưu.
            epsilon -= (INITIAL_EPSILON - FINAL_EPSILON) / EXPLORE

        # Chạy bước môi trường
        x_t1, r_t, terminal = game_state.frame_step(a_t)
        x_t1 = cv2.cvtColor(cv2.resize(x_t1, (80, 80)), cv2.COLOR_BGR2GRAY)
        _, x_t1 = cv2.threshold(x_t1, 1, 255, cv2.THRESH_BINARY)
        x_t1 = np.reshape(x_t1, (80, 80, 1))
        s_t1 = np.append(x_t1, s_t[:, :, :3], axis=2)

        # Lưu trải nghiệm vào Replay Memory
        D.append((s_t, a_t, r_t, s_t1, terminal))
        if len(D) > REPLAY_MEMORY:
            D.popleft()

        # Train khi đủ dữ liệu
        if t > OBSERVE and len(D) >= BATCH:
            minibatch = random.sample(D, BATCH) #  Lấy mẫu ngẫu nhiên từ bộ nhớ
            s_j_batch = [d[0] for d in minibatch]
            a_batch = [d[1] for d in minibatch]
            r_batch = [d[2] for d in minibatch]
            s_j1_batch = [d[3] for d in minibatch]

            readout_j1_batch = sess.run(readout, feed_dict={s: s_j1_batch})
            y_batch = []
            for i in range(len(minibatch)):
                if minibatch[i][4]:
                    y_batch.append(r_batch[i])
                else:
                    y_batch.append(r_batch[i] + GAMMA * np.max(readout_j1_batch[i]))

            sess.run(train_step, feed_dict={y: y_batch, a: a_batch, s: s_j_batch}) # cập nhật trọng số mạng

        s_t = s_t1
        t += 1

        # Lưu mô hình định kỳ
        if t % 10000 == 0:
            save_path = saver.save(sess, os.path.join(save_dir, GAME + '-dqn'), global_step=t)
            print(f"💾 Saved model at timestep {t}: {save_path}")

        # Ghi log huấn luyện
        state = "observe" if t <= OBSERVE else ("explore" if t <= OBSERVE + EXPLORE else "train")
        print(f"TIMESTEP {t} | STATE {state} | EPSILON {epsilon:.5f} | "
              f"ACTION {np.argmax(a_t)} | REWARD {r_t} | D_size {len(D)} | Q_MAX {np.max(readout_t):.5f}")

# ===================== CHẾ ĐỘ PLAY =====================
def playGameOnly():
    try:
        gpus = tf.config.list_physical_devices('GPU')
    except Exception:
        gpus = []
    use_gpu = len(gpus) > 0
    device_name = '/GPU:0' if use_gpu else '/CPU:0'
    print("✅ GPU:" if use_gpu else "⚠️ CPU only", gpus[0] if use_gpu else "")

    config = tf.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True

    with tf.device(device_name):
        sess = tf.InteractiveSession(config=config)
        s, readout, h_fc1 = createNetwork()

        saver = tf.train.Saver()
        checkpoint = tf.train.get_checkpoint_state("saved_networks")
        if checkpoint and checkpoint.model_checkpoint_path:
            saver.restore(sess, checkpoint.model_checkpoint_path)
            print("✅ Loaded model:", checkpoint.model_checkpoint_path)
        else:
            print("❌ No trained model found! Please train first.")
            return

        # --- Khởi tạo game ---
        game_state = game.GameState()
        do_nothing = np.zeros(ACTIONS); do_nothing[0] = 1
        x_t, _, _ = game_state.frame_step(do_nothing)
        x_t = cv2.cvtColor(cv2.resize(x_t, (80, 80)), cv2.COLOR_BGR2GRAY)
        _, x_t = cv2.threshold(x_t, 1, 255, cv2.THRESH_BINARY)
        s_t = np.stack((x_t, x_t, x_t, x_t), axis=2)

        episode, total_reward, total_pipes, max_pipes = 1, 0, 0, 0
        total_actions, correct_actions, total_time = 0, 0, 0

        print("\n🎮 Agent đang tự chơi Flappy Bird...\n")

        while True:
            readout_t = sess.run(readout, feed_dict={s: [s_t]})[0]
            action_index = np.argmax(readout_t)
            a_t = np.zeros([ACTIONS]); a_t[action_index] = 1

            # Thực hiện hành động
            x_t1, r_t, terminal = game_state.frame_step(a_t)
            x_t1 = cv2.cvtColor(cv2.resize(x_t1, (80, 80)), cv2.COLOR_BGR2GRAY)
            _, x_t1 = cv2.threshold(x_t1, 1, 255, cv2.THRESH_BINARY)
            x_t1 = np.reshape(x_t1, (80, 80, 1))
            s_t = np.append(x_t1, s_t[:, :, :3], axis=2)

            total_reward += r_t
            total_actions += 1
            if r_t > 0: correct_actions += 1; total_pipes += 1

            print(f"ACTION {action_index} | REWARD {r_t:.2f} | Q_MAX {np.max(readout_t):.2f}")

            if terminal:
                avg_score = total_reward / episode if episode > 0 else 0
                acc = (correct_actions / total_actions) * 100 if total_actions > 0 else 0
                print(f"\n💀 Kết thúc lượt {episode} | Điểm {total_reward:.1f} | Hành động đúng {acc:.2f}%\n")

                episode += 1
                total_reward = 0

# ===================== MAIN =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "play"], default="train",
                        help="Chọn chế độ: train hoặc play")
    args = parser.parse_args()

    if args.mode == "train":
        with tf.device('/CPU:0'):
            sess = tf.InteractiveSession()
            s, readout, h_fc1 = createNetwork()
            trainNetwork(s, readout, h_fc1, sess)
    else:
        playGameOnly()
