import numpy as np
import cv2
import glob
from scipy.optimize import linear_sum_assignment

def iou(bb1, bb2):
    x1, y1, w1, h1 = bb1
    x2, y2, w2, h2 = bb2

    x1_br, y1_br = x1 + w1, y1 + h1
    x2_br, y2_br = x2 + w2, y2 + h2

    inter_x1 = max(x1, x2)
    inter_y1 = max(y1, y2)
    inter_x2 = min(x1_br, x2_br)
    inter_y2 = min(y1_br, y2_br)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - inter_area

    if union == 0:
        return 0
    return inter_area / union

def hungarian_association(similarity, iou_threshold=0.3):
    if similarity.size == 0:
        return [], list(range(similarity.shape[0])), list(range(similarity.shape[1]))

    row_ind, col_ind = linear_sum_assignment(similarity, maximize=True)
    matches = []
    unmatched_tracks = list(range(similarity.shape[0]))
    unmatched_dets = list(range(similarity.shape[1]))

    for r, c in zip(row_ind, col_ind):
        if similarity[r, c] >= iou_threshold:
            matches.append((r, c))
            unmatched_tracks.remove(r)
            unmatched_dets.remove(c)

    return matches, unmatched_tracks, unmatched_dets

# [frame, id, bb_left, bb_top, bb_width, bb_height, conf, x, y, z]
detections = np.loadtxt("./ADL-Rundle-6/det/Yolov5l/det.txt", delimiter=" ")

frame_detections = {}
for det in detections:
    frame_num = int(det[0])
    frame_detections.setdefault(frame_num, []).append(det)

frame_files = sorted(glob.glob("./ADL-Rundle-6/img1/*.jpg"))
frame_sample = cv2.imread(frame_files[0])
height, width, _ = frame_sample.shape
out = cv2.VideoWriter('./video/tp2_tracking_output.avi', cv2.VideoWriter_fourcc(*'XVID'), 10, (width, height))

max_missed_frames = 10
tracks = {}
next_id = 0
tracking_results = []

print("init from first frame")
first_frame = 1
for det in frame_detections[first_frame]:
    tracks[next_id] = {'bbox': det[2:6], 'missed': 0, 'id': next_id}
    next_id += 1

num_frames = max(frame_detections.keys())

for frame_idx in range(1, num_frames + 1):
    frame = cv2.imread(frame_files[frame_idx - 1])
    current_dets = np.array(frame_detections.get(frame_idx, []))

    if len(current_dets) == 0 and len(tracks) == 0:
        continue

    track_ids = sorted(tracks.keys())
    if len(tracks) == 0:
        for det in current_dets:
            tracks[next_id] = {'bbox': det[2:6], 'missed': 0, 'id': next_id}
            next_id += 1
    else:
        N = len(track_ids)
        M = len(current_dets)
        similarity = np.zeros((N, M))
        for i, tid in enumerate(track_ids):
            for j in range(M):
                similarity[i, j] = iou(tracks[tid]['bbox'], current_dets[j][2:6])

        matches, unmatched_tracks, unmatched_dets = hungarian_association(similarity, iou_threshold=0.3)

        for track_idx, det_idx in matches:
            tid = track_ids[track_idx]
            tracks[tid]['bbox'] = current_dets[det_idx][2:6]
            tracks[tid]['missed'] = 0

        for track_idx in unmatched_tracks:
            tid = track_ids[track_idx]
            tracks[tid]['missed'] += 1

        to_remove = [tid for tid, t in tracks.items() if t['missed'] > max_missed_frames]
        for tid in to_remove:
            del tracks[tid]

        for det_idx in unmatched_dets:
            tracks[next_id] = {'bbox': current_dets[det_idx][2:6], 'missed': 0, 'id': next_id}
            next_id += 1

    for tid, t in tracks.items():
        x, y, w, h = map(int, t['bbox'])
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f'ID {t["id"]}', (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        tracking_results.append([
            frame_idx,
            t['id'],
            x, y, w, h,
            1, -1, -1, -1
        ])

    out.write(frame)
    cv2.imshow('Tracking', frame)
    key = cv2.waitKey(30) & 0xFF
    if key == 27:
        break

tracking_results = np.array(tracking_results)
np.savetxt('tracking_results.txt', tracking_results, fmt='%d,%d,%d,%d,%d,%d,%d,%d,%d,%d', delimiter=',')

cv2.destroyAllWindows()
out.release()
