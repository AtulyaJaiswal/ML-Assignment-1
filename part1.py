import cv2
import numpy as np
from sklearn.decomposition import PCA

# Load video and extract frames
video_path = './video.mp4'
cap = cv2.VideoCapture(video_path)
frames = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
     # Resize to 256x256 for faster processing
    frames.append(cv2.resize(frame, (256, 256))) 
cap.release()


frame_vectors = np.array([f.flatten() for f in frames])

# Applying PCA to reduce the dimensionality of the frame vectors
pca = PCA(0.95)  
reduced_features = pca.fit_transform(frame_vectors)

# Desired duration of the summarised video in seconds
desired_duration = 10 
fps = 20  
n_clusters = min(len(frames), desired_duration * fps)  

# Implementing the K-means algorithm
def k_means(data, k):
    n_samples = data.shape[0]
    selected_indices = []
    

    first_idx = np.random.randint(n_samples)
    selected_indices.append(first_idx)
    
    
    for _ in range(1, k):
        distances = np.zeros(n_samples)
        
       
        for i in range(n_samples):
            min_dist = np.inf
            for j in selected_indices:
                dist = np.linalg.norm(data[i] - data[j])
                if dist < min_dist:
                    min_dist = dist
            distances[i] = min_dist
        
        
        farthest_idx = np.argmax(distances)
        selected_indices.append(farthest_idx)
    
    return selected_indices

# Select keyframes using K-means
selected_indices = k_means(reduced_features, n_clusters)

keyframes = [frames[idx] for idx in sorted(selected_indices)]

# Adjust the frame rate of the keyframes
adjusted_fps = max(1, len(keyframes) // desired_duration)

# Save the keyframes as a video
output_video_path = f'trialVideos/ds{desired_duration}sec_fps{fps}.mp4'
frame_size = (128, 128)


fourcc = cv2.VideoWriter_fourcc(*'mp4v')  
out = cv2.VideoWriter(output_video_path, fourcc, adjusted_fps, frame_size)


for keyframe in keyframes:
    out.write(keyframe)

out.release()