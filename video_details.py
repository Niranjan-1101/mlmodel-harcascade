
import cv2
import os

# Enter your video path
video_path = "classroom.mp4"

# Open video
video = cv2.VideoCapture(video_path)

if not video.isOpened():
    print("Error: Cannot open video")
else:
    # Get video properties
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video.get(cv2.CAP_PROP_FPS)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    # Calculate duration
    duration = total_frames / fps if fps > 0 else 0

    # File size
    file_size = os.path.getsize(video_path) / (1024 * 1024)

    print("VIDEO DETAILS")
    print("----------------------")
    print(f"Width: {width} pixels")
    print(f"Height: {height} pixels")
    print(f"Resolution: {width} x {height}")
    print(f"FPS: {fps}")
    print(f"Total Frames: {total_frames}")
    print(f"Duration: {duration:.2f} seconds")
    print(f"Duration: {duration / 60:.2f} minutes")
    print(f"File Size: {file_size:.2f} MB")

    video.release()
