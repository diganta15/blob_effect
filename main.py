import cv2
import numpy as np
from scipy.spatial import Delaunay
import math

def get_centroid(contour):
    M = cv2.moments(contour)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        return (cx, cy)
    return None

def main():
    # --- CONFIGURATION ---
    input_video_path = 'my_video.mp4'  
    
    cap = cv2.VideoCapture(input_video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video {input_video_path}")
        return

    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30

    print(f"Processing: {original_width}x{original_height} @ {fps} FPS")

    # --- ROBUST WRITER ---
    codecs_to_try = [('mp4v', 'output_tracking.mp4'), ('avc1', 'output_tracking.mp4'), ('MJPG', 'output_tracking.avi')]
    out = None
    for codec, fname in codecs_to_try:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        out = cv2.VideoWriter(fname, fourcc, fps, (original_width, original_height))
        if out.isOpened():
            print(f"Using codec: {codec}")
            break
            
    if not out.isOpened():
        print("Error: No video encoders found.")
        return

    scale_factor = max(0.5, original_width / 1920.0)
    object_detector = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True)

    while True:
        ret, frame = cap.read()
        if not ret: break

        blurred_frame = cv2.GaussianBlur(frame, (5, 5), 0)
        mask = object_detector.apply(blurred_frame)
        _, mask = cv2.threshold(mask, 254, 255, cv2.THRESH_BINARY)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        points = []
        blob_properties = [] 
        min_area = 100 * scale_factor
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > min_area:
                center = get_centroid(cnt)
                if center:
                    points.append(center)
                    blob_properties.append(area)

        points_np = np.array(points)
        line_thickness = max(1, int(2 * scale_factor))
        font_scale = 0.5 * scale_factor

        if len(points_np) >= 4:
            try:
                tri = Delaunay(points_np)
                for simplex in tri.simplices:
                    pt1, pt2, pt3 = points_np[simplex[0]], points_np[simplex[1]], points_np[simplex[2]]
                    cv2.polylines(frame, [np.array([pt1, pt2, pt3], np.int32)], True, (255, 255, 255), line_thickness)
            except: pass

        for i, pt in enumerate(points):
            size = max(int(4 * scale_factor), int(math.sqrt(blob_properties[i]) / 2))
            cv2.rectangle(frame, (pt[0]-size, pt[1]-size), (pt[0]+size, pt[1]+size), (255, 255, 255), line_thickness)
            cv2.putText(frame, f"{pt[0]},{pt[1]}", (pt[0]-size, pt[1]-size-5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), line_thickness)

        out.write(frame)
        
        if cv2.waitKey(1) == ord('q'): break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Done.")

if __name__ == "__main__":
    main()