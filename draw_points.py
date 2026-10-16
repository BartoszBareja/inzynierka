import matplotlib.pyplot as plt

fig = plt.figure()
ax = plt.axes(projection='3d')

csv = open('test.csv', 'r')

lines = csv.readlines()[1865].strip().split(',')

X= []
Y= []
Z= []

count = 0

for i in range(len(lines[2:])):
    if count == 0:
        X.append(float(lines[2:][i]))
    if count == 1:
        Y.append(float(lines[2:][i]))
    if count == 2:
        Z.append(float(lines[2:][i]))
        count = 0
        continue
    count += 1

print(X)
print(Y)
print(Z)

ax.scatter(X, Y, Z, c='r', marker='o')
plt.show()