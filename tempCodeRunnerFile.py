import my_module

model = my_module.Model(2)
model.AddDenseLayer(32, "sigmoid")
model.AddDenseLayer(1, "linear")

x = [[3,7],[1,5],[4,3],[7,9]]
y = [[10],[6],[7],[16]]

model.fit(1000, 0.1, x, y, 4, "mse")
print(model.predict(x))