# EXP-12-FACE-DETECTION-WITH-HAAR-CASCADES
## Face Detection using Haar Cascades with OpenCV and Matplotlib
## NAME : KAVINAYA V
## REGISTER NO : 212225230133

## Aim

To write a Python program using OpenCV to perform the following image manipulations:  
i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above  
- OpenCV library (`opencv-python`)  
- Matplotlib library (`matplotlib`)  
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### ROI Segmentation
1. Read the input image.
2. Define the Region of Interest (ROI).
3. Create a mask for the selected region.
4. Apply the Bitwise AND operation.
5. Display the segmented image.
### Handwriting Detection
1. Read the input image.
2. Convert the image into grayscale.
3. Apply Gaussian blur.
4. Detect edges using Canny.
5. Find contours and draw bounding boxes.
6. Display the detected regions.
### Object Detection using MobileNet-SSD
1. Load the pretrained MobileNet-SSD model.
2. Read the input image.
3. Convert the image into a blob.
4. Perform object detection.
5. Identify objects using class labels.
6. Draw bounding boxes and display the output.


## program 
```
import cv2
import numpy as np
import matplotlib.pyplot as plt

# EXPERIMENT 1: ROI SEGMENTATION USING BITWISE AND

# Step 1: Read the image and convert the image into RGB
image = cv2.imread('ex1 image.jpeg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Step 2: Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

# Step 3: Define the Region of Interest (ROI)
roi = image[100:420, 200:550]

# Create a blank mask
mask = np.zeros_like(image)

# Place ROI on the mask
mask[100:420, 200:550] = roi

# Step 4: Perform bitwise AND
segmented_roi = cv2.bitwise_and(image, mask)

# Step 5: Display segmented ROI
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()


# EXPERIMENT 2: HANDWRITING DETECTION

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image
image = cv2.imread('ex1 image.jpeg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Display original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')

# Step 2: Convert image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Step 3: Apply Gaussian blur
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

# Step 4: Apply Canny edge detection
edges = cv2.Canny(blurred_image, 50, 150)

# Display Canny Edge Detection
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')

# Step 5: Find contours
contours, _ = cv2.findContours(
    edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

# Step 6: Draw bounding boxes
result_image = image.copy()

for contour in contours:
    if cv2.contourArea(contour) > 50:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(
            result_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

# Display handwriting detection result
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')


# EXPERIMENT 3: OBJECT DETECTION USING MOBILENET-SSD

import cv2
import numpy as np
import matplotlib.pyplot as plt
import requests

# Step 1: Download model files
files = {
    'deploy.prototxt':
    'https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt',

    'mobilenet_iter_73000.caffemodel':
    'https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/mobilenet_iter_73000.caffemodel'
}

for filename, url in files.items():
    response = requests.get(url)
    response.raise_for_status()

    with open(filename, 'wb') as f:
        f.write(response.content)

    print(filename, "downloaded successfully!")

# Step 2: Set model files
config_file = 'deploy.prototxt'
weights = 'mobilenet_iter_73000.caffemodel'

# Step 3: Load pretrained DNN model
net = cv2.dnn.readNetFromCaffe(config_file, weights)

# Step 4: Create class labels
class_labels = {
    0: 'background',
    1: 'aeroplane',
    2: 'bicycle',
    3: 'bird',
    4: 'boat',
    5: 'bottle',
    6: 'bus',
    7: 'car',
    8: 'cat',
    9: 'chair',
    10: 'cow',
    11: 'diningtable',
    12: 'dog',
    13: 'horse',
    14: 'motorbike',
    15: 'person',
    16: 'pottedplant',
    17: 'sheep',
    18: 'sofa',
    19: 'train',
    20: 'tvmonitor'
}

# Step 5: Read the image
image = cv2.imread('things.jpeg')
(h, w) = image.shape[:2]

# Convert image to RGB
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Step 6: Create blob
blob = cv2.dnn.blobFromImage(
    image, 0.007843, (300, 300), 127.5
)

# Step 7: Set model and threshold
net.setInput(blob)
detections = net.forward()

# Step 8: Detect objects
for i in range(detections.shape[2]):

    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:

        index = int(detections[0, 0, i, 1])
        label = class_labels[index]

        box = detections[0, 0, i, 3:7] * np.array(
            [w, h, w, h]
        )

        (startX, startY, endX, endY) = box.astype("int")

        # Draw rectangles and labels
        cv2.rectangle(
            image_rgb,
            (startX, startY),
            (endX, endY),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image_rgb,
            label,
            (startX, startY - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2
        )

# Step 9: Display output
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()
```
## output
<img width="812" height="642" alt="Screenshot 2026-12-06 164808" src="https://github.com/user-attachments/assets/8bbd231f-e834-40da-b591-6ca5a1563efe" />
<img width="762" height="610" alt="Screenshot 2026-12-06 164817" src="https://github.com/user-attachments/assets/4a8a2340-3e60-49a4-b8ef-05828c22fd5f" />
<img width="762" height="606" alt="Screenshot 2026-12-06 164826" src="https://github.com/user-attachments/assets/43cf4005-ebd9-4652-8f08-4fd7c01a17ca" />
<img width="762" height="611" alt="Screenshot 2026-12-06 164837" src="https://github.com/user-attachments/assets/c2473bef-a336-4817-ba86-a1cdfa82bb18" />
<img width="762" height="611" alt="Screenshot 2026-12-06 164846" src="https://github.com/user-attachments/assets/d8164b4e-0218-43d1-b517-6c691d1cab40" />
<img width="496" height="610" alt="Screenshot 2026-12-06 164857" src="https://github.com/user-attachments/assets/0a423935-a73c-43ab-8633-9bacdcf7b6bd" />

## Result
Thus,experiments were successfully executed to perform ROI segmentation, handwriting detection, and object detection using OpenCV.
