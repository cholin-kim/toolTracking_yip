import cv2
import copy
from scipy.spatial.transform import Rotation as R
from scipy.optimize import linear_sum_assignment

from img_proc_two_shaft import *
from particle_filter import SimpleParticleFilter

# Initialize
pf_blue = SimpleParticleFilter(num_particles=200, state_dim=6)
pf_yellow = SimpleParticleFilter(num_particles=200, state_dim=6)
lumped_error = np.zeros(6)
max_std =0.01
min_std =0.001
decay_rate = 0.005
noise_std = max_std
pf_blue.predict(noise_std=noise_std)
pf_yellow.predict(noise_std=noise_std)

video_path = "data_1/Left.avi"
cap = cv2.VideoCapture(video_path)

joint_blue_ary = np.load("data_1/psm1_joint_pos.npy")
joint_green_ary = np.load("data_1/psm2_joint_pos.npy")

Tcam_rbBlue = np.identity(4)
Tcam_rbBlue[:3, -1] = np.array([0.05, 0.05, 0.32])
# Tcam_rbBlue[:3, -1] = np.array([0.1, 0.05, 0.32])
# Tcam_rbBlue[:3, :3] = R.from_euler('XY', [-45, -40], degrees=True).as_matrix()
Tcam_rbBlue[:3, :3] = R.from_euler('XY', [-45, -20], degrees=True).as_matrix()
Tcam_rbYellow = np.identity(4)
# Tcam_rbYellow[:3, -1] = np.array([-0.075, 0.05, 0.32])
Tcam_rbYellow[:3, -1] = np.array([-0.0, 0.05, 0.32])
# Tcam_rbYellow[:3, :3] = R.from_euler('XY', [-45, 35], degrees=True).as_matrix()
# Tcam_rbYellow[:3, :3] = R.from_euler('XZ', [-45, 30], degrees=True).as_matrix()
# Tcam_rbYellow[:3, :3] = R.from_euler('ZX', [40, -45], degrees=True).as_matrix()
# Tcam_rbYellow[:3, :3] = R.from_euler('Y', [-45], degrees=True).as_matrix()
# Tcam_rbYellow[:3, :3] = R.from_euler('Z', [45], degrees=True).as_matrix()
Tcam_rbYellow[:3, :3] = R.from_euler('XY', [-20, -20], degrees=True).as_matrix()


# cv2.namedWindow('image', cv2.WINDOW_NORMAL)
# cv2.namedWindow('image', cv2.WINDOW_KEEPRATIO)
cv2.namedWindow('image', cv2.WINDOW_FULLSCREEN)

i = -1
while cap.isOpened():
    i += 1
    ret, img = cap.read()
    if not ret:
        break

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    observed_centrs_blue, img = keypoint_segmentation_centroid(img, "Blue", visualize=False)
    observed_centrs_yellow, img = keypoint_segmentation_centroid(img, "Yellow", visualize=False)
    flag_keyP_blue, flag_keyP_yellow, flag_line = True, True, True
    if len(observed_centrs_blue) == 0:
        flag_keyP_blue = False
    if len(observed_centrs_yellow) == 0:
        flag_keyP_yellow = False


    observed_shaft_lines, img = detect_shaft_with_hough(img, visualize=False)


    if len(observed_shaft_lines) == 0 or len(observed_shaft_lines) != 4:
        if flag_keyP_blue:
            obs_blue = observed_centrs_blue
        if flag_keyP_yellow:
            obs_yellow = observed_centrs_yellow
        flag_line = False
        flag_line = False
    else:
        if flag_keyP_blue:
            obs_blue = np.vstack((observed_centrs_blue, observed_shaft_lines[2:]))
        if flag_keyP_yellow:
            obs_yellow = np.vstack((observed_centrs_yellow, observed_shaft_lines[:2]))



    ####
    # noise_std = 0.0007
    noise_std = 0.001
    ####

    if flag_keyP_blue:
        pf_blue.predict(noise_std=noise_std)
    if flag_keyP_yellow:
        pf_yellow.predict(noise_std=noise_std)

    cur_joint_blue = joint_blue_ary[i]
    cur_joint_yellow = joint_green_ary[i]


    def compute_likelihood_blue(particles, gamma=0.1, threshold=100):
        projected_pts_key, _ = key_point_projection_vectorized(cur_joint_blue, particles, Tcam_rbBlue)

        N = projected_pts_key.shape[0]
        for i in range(N):
            for pt in projected_pts_key[i]:
                cv2.circle(img, tuple(pt), radius=2, color=(0, 255, 255), thickness=5)  # 하늘색

        # projected_pts_shaft, _ = shaft_projection_vectorized(cur_joint_blue, particles, Tcam_rbBlue)
        projected_pts_shaft = []
        if flag_line:
            projected_pts = np.concatenate([projected_pts_key, projected_pts_shaft], axis=1)
        else:
            projected_pts = projected_pts_key

        # projected_pts = projected_pts_key
        C_all = np.linalg.norm(projected_pts[:, :, None, :] - obs_blue[None, None, :, :], axis=3)
        likelihoods = []
        for C in C_all:
            row_idx, col_idx = linear_sum_assignment(C)

            # Only keep assignments with a cost below the threshold.
            valid = C[row_idx, col_idx] < threshold
            row_idx = row_idx[valid]
            col_idx = col_idx[valid]

            m = C.shape[0]  # number of projected points for this particle
            likelihood = (5* np.sum(np.exp(-gamma * C[row_idx, col_idx])) +
                          (m - len(row_idx)) * np.exp(-gamma * threshold))
            likelihoods.append(likelihood)

        return np.array(likelihoods)

    def compute_likelihood_yellow(particles, gamma=0.1, threshold=100):
        projected_pts_key, _ = key_point_projection_vectorized(cur_joint_yellow, particles, Tcam_rbYellow)
        N = projected_pts_key.shape[0]
        for i in range(N):
            for pt in projected_pts_key[i]:
                cv2.circle(img, tuple(pt), radius=2, color=(255, 255, 0), thickness=5)  # 노란색
        # projected_pts_shaft, _ = shaft_projection_vectorized(cur_joint_yellow, particles, Tcam_rbYellow)
        projected_pts_shaft = []
        if flag_line:
            projected_pts = np.concatenate([projected_pts_key, projected_pts_shaft], axis=1)

        else:
            projected_pts = projected_pts_key

        # projected_pts = projected_pts_key
        C_all = np.linalg.norm(projected_pts[:, :, None, :] - obs_yellow[None, None, :, :], axis=3)
        likelihoods = []
        for C in C_all:
            row_idx, col_idx = linear_sum_assignment(C)

            # Only keep assignments with a cost below the threshold.
            valid = C[row_idx, col_idx] < threshold
            row_idx = row_idx[valid]
            col_idx = col_idx[valid]

            m = C.shape[0]  # number of projected points for this particle
            likelihood = (5* np.sum(np.exp(-gamma * C[row_idx, col_idx])) +
                          (m - len(row_idx)) * np.exp(-gamma * threshold))
            likelihoods.append(likelihood)

        return np.array(likelihoods)


    if flag_keyP_blue:      # 점이 아무것도 안보이는 경우에는 particle filter 가만히 냅두기
        pf_blue.update(compute_likelihood_blue)
    if flag_keyP_yellow:
        pf_yellow.update(compute_likelihood_yellow)

    lumped_error_blue = pf_blue.estimate()
    lumped_error_yellow = pf_yellow.estimate()
    print(f'lumped error Blue :', lumped_error_blue)
    print(f'lumped error Yellow :', lumped_error_yellow)



    # Blue
    projected_p, _ = key_point_projection(cur_joint_blue, lumped_error_blue, Tcam_rbBlue)  # lumped error를 포함하여 예측
    for p_ in projected_p:
    # for ind_p in range(len(row_idx)):
    #     if row_idx[ind_p] >= len(projected_p): continue
    #     p_ = projected_p[row_idx[ind_p]]
        cv2.circle(img, p_, 5, (255, 0, 0), thickness=10)


    # projected_p, _ = key_point_projection(cur_joint_blue, np.zeros(6), Tcam_rbBlue)  # lumped error를 포함하지 않고 예측
    # # print(projected_p)
    # for p_ in projected_p:
    # # for ind_p in range(len(row_idx)):
    # #     if row_idx[ind_p] >= len(projected_p): continue
    # #     p_ = projected_p[row_idx[ind_p]]
    #     cv2.circle(img, p_, 1, (0, 255, 0), thickness=10)

    # projected_p, _ = shaft_projection(cur_joint_blue, lumped_error_blue, cmd.get_base2cam_blue(), img, visualize=True)


    # Yellow
    projected_p, _ = key_point_projection(cur_joint_yellow, lumped_error_yellow, Tcam_rbYellow)  # lumped error를 포함하여 예측
    for p_ in projected_p:
    # for ind_p in range(len(row_idx)):
    #     if row_idx[ind_p] >= len(projected_p): continue
    #     p_ = projected_p[row_idx[ind_p]]
        cv2.circle(img, p_, 1, (255, 100, 100), thickness=10)


    # projected_p, _ = key_point_projection(cur_joint_yellow, np.zeros(6), Tcam_rbYellow)  # lumped error를 포함하지 않고 예측
    # # print(projected_p)
    # for p_ in projected_p:
    # # for ind_p in range(len(row_idx)):
    # #     if row_idx[ind_p] >= len(projected_p): continue
    # #     p_ = projected_p[row_idx[ind_p]]
    #     cv2.circle(img, p_, 1, (0, 255, 0), thickness=10)

    # projected_p, _ = shaft_projection(cur_joint_yellow, lumped_error_yellow, cmd.get_base2cam_yellow(), img, visualize=True)
    # cv2.putText(img, f'{np.mean(fps, dtype=int)} fps', (500, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), thickness=2,
    #             lineType=cv2.LINE_AA)

    cv2.imshow('image', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    key = cv2.waitKey(0)
    if key == ord('q'):
        cv2.destroyAllWindows()
        break
    continue


# out.release()