"""
猜数字游戏 —— 我的第一个 GitHub 分支练习
"""
import random


def play():
    answer = random.randint(1, 100)
    attempts = 0

    print("🎯 我想了一个 1-100 之间的数字，猜猜看？")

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
