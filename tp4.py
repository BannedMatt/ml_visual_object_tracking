import numpy as np
import cv2
import glob
from scipy.optimize import linear_sum_assignment
from numpy.linalg import inv
from KalmanFilter import KalmanFilter
import onnxruntime as ort

class ReIDExtractor:
    def __init__(self, model_path, roi_width=64, roi_height=128):
        self.session = ort.InferenceSession(model_path)
        self.roi_width = roi_width
        self.roi_height = roi_height
        
        self.roi_means = np.array([0.485, 0.456, 0.406]) * 255
        self.roi_stds = np.array([0.229, 0.224, 0.225]) * 255
        
    def preprocess_patch(self, im_crop):
        roi_input = cv2.resize(im_crop, (self.roi_width, self.roi_height))
        roi_input = cv2.cvtColor(roi_input, cv2.COLOR_BGR2RGB)
        roi_input = (roi_input.astype(np.float32) - self.roi_means) / self.roi_stds
        roi_input = np.moveaxis(roi_input, -1, 0)  # HWC -> CHW
        return roi_input
    
    def extract_features(self, frame, bbox):
        x, y, w, h = map(int, bbox)
        
        x = max(0, x)
        y = max(0, y)
        x_br = min(frame.shape[1], x + w)
        y_br = min(frame.shape[0], y + h)
        
        patch = frame[y:y_br, x:x_br]
        if patch.size == 0 or patch.shape[0] == 0 or patch.shape[1] == 0:
            return None
            
        try:
            preprocessed = self.preprocess_patch(patch)
            preprocessed = np.expand_dims(preprocessed, axis=0)
            
            input_name = self.session.get_inputs()[0].name
            features = self.session.run(None, {input_name: preprocessed})[0]
            
            features = features / (np.linalg.norm(features) + 1e-12)
            return features.flatten()
        except Exception as e:
            print(f"Error extracting features: {e}")
            return None

def bbox_to_centroid(bbox):
    x, y, w, h = bbox
    return np.array([x + w/2, y + h/2])

def centroid_to_bbox(centroid, w, h):
    cx, cy = centroid
    return np.array([cx - w/2, cy - h/2, w, h])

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

def cosine_similarity(feat1, feat2):
    if feat1 is None or feat2 is None:
        return 0
    return np.dot(feat1, feat2) / (np.linalg.norm(feat1) * np.linalg.norm(feat2) + 1e-12)

def euclidean_similarity(feat1, feat2):
    if feat1 is None or feat2 is None:
        return 0
    dist = np.linalg.norm(feat1 - feat2)
    return 1 / (1 + dist)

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

#sorting detections frame by frame
frame_detections = {}
for det in detections:
    frame_num = int(det[0])
    frame_detections.setdefault(frame_num, []).append(det)

frame_files = sorted(glob.glob("./ADL-Rundle-6/img1/*.jpg"))
frame_sample = cv2.imread(frame_files[0])
height, width, _ = frame_sample.shape
out = cv2.VideoWriter('./video/tp4_tracking_output.avi', cv2.VideoWriter_fourcc(*'XVID'), 10, (width, height))

reid_extractor = ReIDExtractor("reid_osnet_x025_market1501.onnx")

#kalman parameters
dt = 1.0  #time step
u_x, u_y = 0, 0
std_acc = 1.0
x_std_meas, y_std_meas = 5.0, 5.0

#tracking params
max_missed_frames = 10
alpha = 0.6
beta = 0.4
feature_smooth = 0.9

tracks = {}
next_id = 0
tracking_results = []

print("init from first frame")
first_frame = 1
first_frame_img = cv2.imread(frame_files[first_frame - 1])
for det in frame_detections[first_frame]:
    bbox = det[2:6]
    kf = KalmanFilter(dt, u_x, u_y, std_acc, x_std_meas, y_std_meas)
    centroid = bbox_to_centroid(bbox)
    kf.x_k_hat = np.array([centroid[0], centroid[1], 0, 0])  #initialize state [x, y, vx, vy]
    
    feature = reid_extractor.extract_features(first_frame_img, bbox)
    
    tracks[next_id] = {
        'bbox': bbox,
        'missed': 0,
        'id': next_id,
        'kf': kf,
        'feature': feature
    }
    next_id += 1

num_frames = max(frame_detections.keys())
print(f"num frames: {num_frames}")

for frame_idx in range(1, num_frames + 1):
    frame = cv2.imread(frame_files[frame_idx - 1])
    current_dets = np.array(frame_detections.get(frame_idx, []))

    if len(current_dets) == 0 and len(tracks) == 0:
        continue

    track_ids = sorted(tracks.keys())
    for tid in track_ids:
        predicted_centroid = tracks[tid]['kf'].predict()
        w, h = tracks[tid]['bbox'][2], tracks[tid]['bbox'][3]
        tracks[tid]['bbox'] = centroid_to_bbox(predicted_centroid, w, h)

    if len(tracks) == 0:
        #no existing tracks + create new ones
        for det in current_dets:
            bbox = det[2:6]
            kf = KalmanFilter(dt, u_x, u_y, std_acc, x_std_meas, y_std_meas)
            centroid = bbox_to_centroid(bbox)
            kf.x_k_hat = np.array([centroid[0], centroid[1], 0, 0])
            
            feature = reid_extractor.extract_features(frame, bbox)
            
            tracks[next_id] = {
                'bbox': bbox,
                'missed': 0,
                'id': next_id,
                'kf': kf,
                'feature': feature
            }
            next_id += 1
    else:
        N = len(track_ids)
        M = len(current_dets)
        similarity = np.zeros((N, M))
        
        det_features = []
        for j in range(M):
            det_bbox = current_dets[j][2:6]
            det_feature = reid_extractor.extract_features(frame, det_bbox)
            det_features.append(det_feature)
        
        for i, tid in enumerate(track_ids):
            track_feature = tracks[tid]['feature']
            
            for j in range(M):
                det_bbox = current_dets[j][2:6]
                det_feature = det_features[j]
                
                #iou similarity
                iou_sim = iou(tracks[tid]['bbox'], det_bbox)
                
                #appearance similarity
                if det_feature is not None and track_feature is not None:
                    appearance_sim = cosine_similarity(track_feature, det_feature)
                else:
                    appearance_sim = 0
                
                #combined similarity
                similarity[i, j] = alpha * iou_sim + beta * appearance_sim

        matches, unmatched_tracks, unmatched_dets = hungarian_association(similarity, iou_threshold=0.25)

        #update tracks
        for track_idx, det_idx in matches:
            tid = track_ids[track_idx]
            det_bbox = current_dets[det_idx][2:6]
            det_centroid = bbox_to_centroid(det_bbox)
            
            #update Kalman filter
            tracks[tid]['kf'].update(det_centroid)
            
            #update bbox
            filtered_centroid = tracks[tid]['kf'].x_k_hat[0:2]
            w, h = det_bbox[2], det_bbox[3]
            tracks[tid]['bbox'] = centroid_to_bbox(filtered_centroid, w, h)
            tracks[tid]['missed'] = 0
            
            #update appearance feature
            new_feature = det_features[det_idx]
            if new_feature is not None:
                if tracks[tid]['feature'] is not None:
                    tracks[tid]['feature'] = feature_smooth * tracks[tid]['feature'] + (1 - feature_smooth) * new_feature
                else:
                    tracks[tid]['feature'] = new_feature

        #unmatched tracks
        for track_idx in unmatched_tracks:
            tid = track_ids[track_idx]
            tracks[tid]['missed'] += 1

        #track removal when missing enough frames
        to_remove = [tid for tid, t in tracks.items() if t['missed'] > max_missed_frames]
        for tid in to_remove:
            del tracks[tid]

        #create new tracks
        for det_idx in unmatched_dets:
            bbox = current_dets[det_idx][2:6]
            kf = KalmanFilter(dt, u_x, u_y, std_acc, x_std_meas, y_std_meas)
            centroid = bbox_to_centroid(bbox)
            kf.x_k_hat = np.array([centroid[0], centroid[1], 0, 0])
            
            feature = det_features[det_idx]
            
            tracks[next_id] = {
                'bbox': bbox,
                'missed': 0,
                'id': next_id,
                'kf': kf,
                'feature': feature
            }
            next_id += 1

    #visualization
    for tid, t in tracks.items():
        x, y, w, h = map(int, t['bbox'])
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f'ID {t["id"]}', (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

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
    
    if frame_idx % 50 == 0:
        print(f"Processed frame {frame_idx}/{num_frames}")

tracking_results = np.array(tracking_results)
np.savetxt('tracking_results_tp4.txt', tracking_results, fmt='%d,%d,%d,%d,%d,%d,%d,%d,%d,%d', delimiter=',')

cv2.destroyAllWindows()
out.release()