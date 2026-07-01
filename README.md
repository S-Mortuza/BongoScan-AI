# BongoScan AI  
### Robust Bangla Document Layout Analyzer for Noisy Mobile-Captured Documents

**Course:** CSE465.2 Pattern Recognition  
**Project Type:** Deep Learning / Computer Vision / Document Layout Analysis  
**Project Status:** Project Idea / Proposal Stage  

---

## Student Information

**Name:** Sayeed Mortuza | Md. Abu Sufian Protik
**Department:** Computer Science and Engineering  

---

## Team Members

| Name | Student ID | Role |
|---|---|---|
| Sayeed Mortuza | 2311448042 | Project Lead / Model Development |
| Md. Abu Sufian Protik | 2312234042| Dataset Preparation & Annotation |
| Member 3 | ID | Evaluation & Report Writing |

---

## Project Overview

BongoScan AI is a deep learning-based Bangla document layout analysis system.  
The main goal of this project is to detect and localize important layout elements from Bangla documents, especially documents captured using mobile phone cameras.

In real life, many Bangla documents are not perfectly scanned. They may contain blur, shadow, low light, rotation, skew, camera perspective distortion, or noisy backgrounds. These problems make OCR and document digitization difficult.

BongoScan AI aims to solve this problem by detecting document regions such as paragraphs, tables, images, headings, stamps, and signatures using object detection models.

---

## Problem Statement

Bangla document digitization is still challenging because many documents are captured in real-world conditions using mobile phones. These images often contain:

- Blur
- Shadow
- Low lighting
- Skewed or tilted pages
- Perspective distortion
- Mixed Bangla text, tables, images, stamps, and signatures

Traditional OCR systems perform poorly when the document layout is not detected properly. Therefore, before applying OCR, it is important to understand the structure of the document.

This project focuses on Bangla document layout detection to make OCR and document understanding more accurate and reliable.

---

## Why This Project Is Important

This project is important because Bangla documents are widely used in Bangladesh in areas such as:

- Academic documents
- Government forms
- Certificates
- Notices
- Reports
- Bank documents
- Office files
- Scanned papers
- Mobile-captured documents

A successful Bangla document layout analyzer can help in:

- Bangla OCR improvement
- Automatic document digitization
- Information extraction
- Digital archiving
- Smart document scanning systems
- AI-based office automation

---

## Proposed Solution

The proposed system will take a Bangla document image as input and detect different layout components using a deep learning-based object detection model.

### Input

A Bangla document image captured from:

- Mobile camera
- Scanner
- PDF page
- Noisy real-world environment

### Output

The system will generate bounding boxes around different document layout elements.

Example output classes:

- Heading
- Paragraph / Text Block
- Table
- Image / Figure
- Stamp
- Signature
- Header / Footer

---

## Approach

The project will follow a computer vision-based object detection pipeline.

### Main Steps

1. Collect or use Bangla document layout dataset
2. Prepare document images and annotations
3. Apply preprocessing and augmentation
4. Train an object detection model
5. Detect layout elements from document images
6. Evaluate model performance
7. Build a final demo system

---

## Methods and Tools

### Deep Learning Models

Possible models for this project:

- YOLOv8
- YOLOv10
- DocLayout-YOLO
- Faster R-CNN
- Mask R-CNN

The primary model for the initial implementation will be YOLO-based because YOLO is fast, lightweight, and suitable for real-time object detection.

### Tools and Libraries

- Python
- OpenCV
- PyTorch
- Ultralytics YOLO
- NumPy
- Pandas
- Matplotlib
- Google Colab
- GitHub

---

## Dataset Plan

For this project, we may use existing Bangla document layout datasets and also create a small custom test set using real mobile-captured Bangla documents.

Possible dataset sources:

- Bangla document layout dataset
- Scanned Bangla document images
- Mobile-captured Bangla document images
- Manually annotated document images

The dataset will be annotated using bounding boxes for different layout elements.

---

## Data Augmentation

To make the model robust for real-world mobile-captured documents, the following augmentation techniques may be used:

- Rotation
- Blur
- Brightness change
- Shadow effect
- Skew transformation
- Perspective distortion
- Noise addition
- JPEG compression

These augmentations will help the model perform better on noisy and imperfect document images.

---

## Evaluation Plan

The success of the project will be measured using object detection evaluation metrics.

### Evaluation Metrics

- Precision
- Recall
- F1-score
- mAP@50
- mAP@50:95
- Inference time
- Model size
- Performance under noise, blur, shadow, and skew

A good model should detect document layout elements accurately and should also work reasonably well on noisy mobile-captured images.

---

## Expected Deliverables

At the end of the project, the following deliverables will be submitted:

- Project proposal / presentation
- Source code
- Trained model
- Dataset preparation details
- Evaluation results
- Final report
- Demo output with detected bounding boxes
- GitHub repository

---

## Repository Structure

```text
BongoScan-AI-CSE465/
│
├── README.md
├── proposal/
│   └── project_idea_presentation.pptx
│
├── dataset/
│   └── README.md
│
├── notebooks/
│   └── training_notebook.ipynb
│
├── src/
│   ├── train.py
│   ├── detect.py
│   └── utils.py
│
├── models/
│   └── trained_model.pt
│
├── results/
│   ├── sample_outputs/
│   └── evaluation_results.csv
│
├── reports/
│   └── final_report.pdf
│
└── requirements.txt
```

---

## Project Workflow

```text
Bangla Document Image
        ↓
Preprocessing
        ↓
Layout Detection Model
        ↓
Bounding Box Prediction
        ↓
Detected Layout Elements
        ↓
OCR / Information Extraction Support
```

---

## Expected Impact

BongoScan AI can help improve Bangla document digitization by detecting the structure of documents before OCR. This can make Bangla OCR systems more accurate and useful in real-world applications.

The project can be useful for:

- Students
- Offices
- Government document processing
- Banks
- Educational institutions
- Digital archive systems
- Bangla OCR-based applications

---

## Future Work

In the future, this project can be extended by:

- Adding OCR after layout detection
- Supporting handwritten Bangla documents
- Building a mobile application
- Improving performance on complex documents
- Creating a larger real-world Bangla document dataset
- Adding table structure recognition
- Deploying the model as a web application

---

## Team Rules

1. Do not push directly to the `main` branch.
2. Every member must work on their own branch.
3. Create a pull request before merging code.
4. Keep code, dataset, models, results, and reports in separate folders.
5. Write clear commit messages.
6. Do not upload unnecessary large files directly to GitHub.
7. Keep the repository clean and organized.

---

## Branch Naming Convention

```text
sayeed-dev
member2-dev
member3-dev
```

---

## Commit Message Examples

```text
Add initial README file
Add project proposal slides
Add dataset preparation notebook
Add YOLO training notebook
Update evaluation results
Fix detection script
```

---

## License

This project is developed for academic purposes as part of the CSE465.2 Pattern Recognition course.

---

## Project Title

**BongoScan AI: A Deep Learning-Based Bangla Document Layout Analyzer for Noisy Mobile-Captured Documents**
