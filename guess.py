"""
猜数字游戏 —— 我的第一个 GitHub 分支练习
"""
import random


def choose_difficulty():
    """选择难度，返回最大数字"""
    print("🎮 选择难度：")
    print("  1. 简单 (1-50)")
    print("  2. 中等 (1-100)")
    print("  3. 困难 (1-200)")
    while True:
        choice = input("请输入 1/2/3: ").strip()
        if choice == "1":
            return 50
        elif choice == "2":
            return 100
        elif choice == "3":
            return 200
        print("⚠️  请输入 1、2 或 3")


def play():
    max_num = choose_difficulty()
    answer = random.randint(1, max_num)
    attempts = 0

    print(f"🎯 我想了一个 1-{max_num} 之间的数字，猜猜看？")

    while True:
        try:
            guess = int(input("你的猜测: "))
        except ValueError:
            print("⚠️  请输入数字！")
            continue

        attempts += 1

        if guess < answer:
            print("📈 太小了，再试试！")
        elif guess > answer:
            print("📉 太大了，再试试！")
        else:
            print(f"🎉 答对了！你用了 {attempts} 次猜中。")
            break


if __name__ == "__main__":
    play()
