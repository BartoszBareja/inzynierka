import matplotlib.pyplot as plt
import subprocess

fig = plt.figure()
ax = plt.axes(projection="3d")

csv = open("test.csv", "r")

all_lines = csv.readlines()[1:]

rows = len(all_lines) - 10

frame = 0

for ii in range(0, rows, 10):
    print(ii)
    lines = all_lines[ii].strip().split(",")
    X = []
    Y = []
    Z = []

    values = lines[2:]

    for i in range(0, len(values), 3):
        if values[i] == "" or values[i + 1] == "" or values[i + 2] == "":
            continue
        X.append(float(values[i]))
        Y.append(float(values[i + 1]))
        Z.append(float(values[i + 2]))

    ax.cla()
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_zlim(0, 2)
    ax.scatter(X, Y, Z, c="r", marker="o")
    plt.savefig(f"plots/plots_{frame}.png")
    frame += 1


subprocess.call(
    [
        "ffmpeg",
        "-y",
        "-framerate",
        "8",
        "-i",
        "plots/plots_%d.png",
        "-pix_fmt",
        "yuv420p",
        "plots/video.mp4",
    ]
)
