from keras.models import Sequential
from sklearn.metrics import balanced_accuracy_score

from load_files import load_files, load_takes_files
from keras import layers
from data_prepare import prepare_files, prepare_files_with_proportions
from models import load_rtmlib, get_rtmlib_keypoints

prepare_files(load_rtmlib(), get_rtmlib_keypoints)

X_train, y_train, X_test, y_test = load_takes_files(
    "func_files/processed_files_mocap", "func_files/processed_files_kinect"
)

norm = layers.Normalization()
norm.adapt(X_train)

model = Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(128, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(6, activation="softmax"),
])


model.compile(
    optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
)

mocap_mean, mocap_std = X_train.mean(axis=0), X_train.std(axis=0)
kinect_mean, kinect_std = X_test.mean(axis=0), X_test.std(axis=0)

X_train = (X_train - mocap_mean) / mocap_std
X_test = (X_test - kinect_mean) / kinect_std

model.fit(X_train, y_train, epochs=20)

print(model.evaluate(X_test, y_test))

preds = model.predict(X_test).argmax(axis=1)

print(balanced_accuracy_score(y_test, preds))