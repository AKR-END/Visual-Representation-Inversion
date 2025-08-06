import cv2
import os
import argparse
from pathlib import Path

def extract_frames(video_path, output_dir, frame_rate=None, start_time=None, end_time=None):
    """
    Extract frames from a video file.
    
    Args:
        video_path (str): Path to the video file
        output_dir (str): Directory to save extracted frames
        frame_rate (int, optional): Extract every Nth frame. If None, extract all frames
        start_time (float, optional): Start time in seconds
        end_time (float, optional): End time in seconds
    """
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    
    print(f"Video: {video_path}")
    print(f"FPS: {fps}")
    print(f"Total frames: {total_frames}")
    print(f"Duration: {duration:.2f} seconds")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate frame range
    start_frame = 0
    end_frame = total_frames
    
    if start_time is not None:
        start_frame = int(start_time * fps)
    
    if end_time is not None:
        end_frame = int(end_time * fps)
    
    # Extract frames
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Check if we're within the specified time range
        if frame_count >= start_frame and frame_count <= end_frame:
            # Check if we should save this frame based on frame_rate
            if frame_rate is None or frame_count % frame_rate == 0:
                # Save frame
                frame_filename = f"frame_{saved_count:06d}.jpg"
                frame_path = os.path.join(output_dir, frame_filename)
                cv2.imwrite(frame_path, frame)
                saved_count += 1
                
                if saved_count % 10 == 0:
                    print(f"Saved {saved_count} frames...")
        
        frame_count += 1
    
    cap.release()
    print(f"Extraction complete! Saved {saved_count} frames to {output_dir}")

def main():
    parser = argparse.ArgumentParser(description='Extract frames from video files')
    parser.add_argument('--input_dir', default='.', help='Directory containing video files')
    parser.add_argument('--output_dir', default='extracted_frames', help='Output directory for frames')
    parser.add_argument('--frame_rate', type=int, help='Extract every Nth frame (e.g., 30 for every 30th frame)')
    parser.add_argument('--start_time', type=float, help='Start time in seconds')
    parser.add_argument('--end_time', type=float, help='End time in seconds')
    parser.add_argument('--video_extensions', nargs='+', default=['.mov', '.mp4', '.avi', '.mkv'], 
                       help='Video file extensions to process')
    
    args = parser.parse_args()
    
    # Find all video files in the input directory
    video_files = []
    for ext in args.video_extensions:
        video_files.extend(Path(args.input_dir).glob(f"*{ext}"))
        video_files.extend(Path(args.input_dir).glob(f"*{ext.upper()}"))
    
    if not video_files:
        print(f"No video files found in {args.input_dir}")
        return
    
    print(f"Found {len(video_files)} video files:")
    for video_file in video_files:
        print(f"  - {video_file}")
    
    # Process each video file
    for video_file in video_files:
        print(f"\nProcessing {video_file}...")
        
        # Create output directory for this video
        video_name = video_file.stem
        video_output_dir = os.path.join(args.output_dir, video_name)
        
        extract_frames(
            str(video_file),
            video_output_dir,
            args.frame_rate,
            args.start_time,
            args.end_time
        )

if __name__ == "__main__":
    main()