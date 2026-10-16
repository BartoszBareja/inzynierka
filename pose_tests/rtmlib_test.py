import cv2
from rtmlib import Wholebody, draw_skeleton
from coco_class import CocoPoseFrame

img = cv2.imread('../test_data/KinectRecording_100.jpg')

device = 'cpu'  # cpu, cuda, mps
backend = 'onnxruntime'  # opencv, onnxruntime, openvino
openpose_skeleton = False  # True for openpose-style (required for animals), False for mmpose-style

wholebody = Wholebody(to_openpose=openpose_skeleton,
                      mode='balanced',  # 'performance', 'lightweight', 'balanced'. Default: 'balanced'
                      backend=backend, device=device)
keypoints, scores = wholebody(img)

test_pose = CocoPoseFrame(keypoints[0], scores[0])

print(test_pose.get_all_angles_from_frame())

# visualize
# if you want to use black background instead of original image,
# img = np.zeros(img.shape, dtype=np.uint8)
img = draw_skeleton(img, keypoints, scores, kpt_thr=0.1)
cv2.imshow('img', img)
cv2.waitKey(0)