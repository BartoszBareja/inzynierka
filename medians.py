from sklearn.metrics import balanced_accuracy_score

from data_prepare import get_points, get_all_angles_and_proportions
from load_files import load_medians
from models import load_mmpose, get_mmpose_keypoints
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

# get_points(load_mmpose(), get_mmpose_keypoints, min_score=0.4)

# get_all_angles_and_proportions("processed_files/users_files_kinect", "processed_files/angles_kinect")
# get_all_angles_and_proportions("processed_files/users_files_mocap", "processed_files/angles_mocap")

X_train, y_train, X_test, y_test = load_medians("processed_files/angles_mocap", "processed_files/angles_kinect")

RF_small = RandomForestClassifier(n_estimators=10)
RF_big = RandomForestClassifier(n_estimators=200)
SVM = LinearSVC()

models = {"RF_small": RF_small, "RF_big": RF_big, "SVM": SVM}

for key, model in models.items():
    print(key)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    print(balanced_accuracy_score(y_test, preds))
