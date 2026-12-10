
import os
import runpy
import sys


def main():
    print("程序正在加载--")

    # 关键：用本文件所在目录拼出绝对路径，不依赖“当前工作目录”
    root = os.path.dirname(os.path.abspath(__file__))
    target = os.path.join(root, "experiments", "run_all.py")

    # 让 run_all.py 里的 argparse 读到命令行参数（--quick 等）
    sys.argv = [target] + sys.argv[1:]

    runpy.run_path(target, run_name="__main__")

    print("程序运行结束--")


if __name__ == "__main__":
    main()