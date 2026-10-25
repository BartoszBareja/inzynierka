from video_data import get_distances_from_video

# trim_file("func_files/users_files_mocap/person_01_take01.csv", "test.csv")

lines = open("test.csv").readlines()

distances = get_distances_from_video("func_files/users_files_kinect/person01_take01.avi", "test_kinect.csv")

