import cv2
import numpy as np
import os

#--------------------------------------
# PRAMETERS
#--------------------------------------
K = 3  # Number of Gaussian distributions in the mixture
ALPHA = 0.01  # Learning rate for weight updates
T = 0.5 # Threshold for background proportion
INIT_VAR = 400  # high initial variance for new Gaussians


# Function to initialize the mixture of Gaussians for each pixel
def initialize_mog(height, width):
    mog = {
        'weights': np.zeros((height, width, K)),  # Weights of the Gaussians
        'means': np.zeros((height, width, K, 3)),  # Means (RGB values)
        'variances': np.zeros((height, width, K)) + INIT_VAR,  # Variances
        'background_model': np.zeros((height, width, 3), dtype=np.uint8)  # Background model
    }
    return mog

# Function to update the mixture of Gaussians for a pixel
def update_mog(mog, x, y, pixel_value):
    matched = False
    for k in range(K):
        #storing in temp variables for easy access during calculations
        mean = mog['means'][x, y, k]
        var = mog['variances'][x, y, k]
        # Calculating the euclidian distance between the pixel value and the mean of the Gaussian distribution
        diff = pixel_value - mean   
        dist = np.sum(diff**2)

        if dist < 2.5 * var:
            matched = True

            #--------------------------------------
            #Update the Gaussian distribution
            #--------------------------------------

            #Rho calculation for weight update
            rho = ALPHA * (1 / (np.sqrt(2 * np.pi * var))) * np.exp(-dist / (2 * var))
             # Update the mean according to the formula       
            mog['means'][x, y, k] = (1 - rho) * mean + rho * pixel_value  
            # Update the variance according to the formula
            mog['variances'][x, y, k] = (1 - rho) * var + rho * np.sum(diff**2)    

            # Update the weight according to the formula  here, we are updating the weight of the matched Gaussian distribution i.e. kronic delta function = 1
            mog['weights'][x, y, k] = (1 - ALPHA) * mog['weights'][x, y, k] + ALPHA       
        else:
            mog['weights'][x, y, k] = (1 - ALPHA) * mog['weights'][x, y, k]



    if not matched:
        #if no match is found, add a new Gaussian distribution with the initaial values of parmeters replacing the least weighted Gaussian distribution
        min_weight_index = np.argmin(mog['weights'][x, y])
        mog['means'][x, y, min_weight_index] = pixel_value
        mog['variances'][x, y, min_weight_index] = INIT_VAR
        mog['weights'][x, y, min_weight_index] = ALPHA

    # Normalize the weights so that sum of weights = 1
    mog['weights'][x, y] /= np.sum(mog['weights'][x, y])            
    # Sort the Gaussian distributions based on the weights
    order = np.argsort(mog['weights'][x, y] / np.sqrt(mog['variances'][x, y]))[::-1]    

    mog['weights'][x, y] = mog['weights'][x, y][order]
    mog['means'][x, y] = mog['means'][x, y][order]
    mog['variances'][x, y] = mog['variances'][x, y][order]


    # Update the background model
    cumulative_weight = 0
    for k in range(K):
        cumulative_weight += mog['weights'][x, y, k]
        if cumulative_weight > T:       
            mog['background_model'][x, y] = mog['means'][x, y, k]
            break


# Function to perform background subtraction on a video and save results
def mog_background_subtraction(video_path):

    # read the video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    #initiliaze the video properties height, width and fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

     # Initialize the mixture of Gaussians for each pixel
    mog = initialize_mog(height, width)     

     # Create output folder
    output_folder = f"{video_path}, LR {ALPHA},VAR {INIT_VAR},T {T}"
    os.makedirs(output_folder, exist_ok=True)          

    # Define video writer objects
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out_foreground = cv2.VideoWriter(os.path.join(output_folder, 'foreground_mask.avi'), fourcc, fps, (width, height), isColor=False)
    out_background = cv2.VideoWriter(os.path.join(output_folder, 'background.avi'), fourcc, fps, (width, height), isColor=True)
    out_foreground_color = cv2.VideoWriter(os.path.join(output_folder, 'foreground.avi'), fourcc, fps, (width, height), isColor=True)

    # Process the video frame by frame
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = frame.astype(np.float32)
        fg_mask = np.zeros((height, width), dtype=np.uint8)

        
        for x in range(height):
            for y in range(width):
                pixel_value = frame[x, y]           # Process for each pixel in the frame
                update_mog(mog, x, y, pixel_value)
                # Check if the pixel is a foreground pixel and update the mask accordingly
                if np.linalg.norm(pixel_value - mog['background_model'][x, y]) > 2.5 * np.sqrt(mog['variances'][x, y, 0]):
                    fg_mask[x, y] = 255  # Foreground pixel

        # Apply the mask to the frame to get the foreground
        foreground = cv2.bitwise_and(frame.astype(np.uint8), frame.astype(np.uint8), mask=fg_mask)


        # Save frames to video files
        out_foreground.write(fg_mask)
        out_background.write(mog['background_model'].astype(np.uint8))
        out_foreground_color.write(foreground)

        # Display results
        cv2.imshow("Original Frame", frame.astype(np.uint8))
        cv2.imshow("Foreground Mask", fg_mask)
        cv2.imshow("Background Model", mog['background_model'].astype(np.uint8))
        cv2.imshow("Foreground", foreground)    

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    # Release video capture and writer objects
    cap.release()
    out_foreground.release()
    out_background.release()
    out_foreground_color.release()  
    cv2.destroyAllWindows()

# Run the function with the video path
mog_background_subtraction("video.mp4")



