# BongoScan AI — GitHub-এ আপলোড করার নিয়ম

## ১. Repository তৈরি

GitHub-এ sign in করে [New repository](https://github.com/new) খোলো।

**Repository name:**

```text
bongoscan-ai
```

**Description:**

```text
Bangla document layout analysis with YOLOv8: four-class region detection, mobile-noise experiments, a Gradio demo, and OCR-ready crop export.
```

Portfolio হিসেবে দেখাতে চাইলে **Public**, শুধু নির্দিষ্ট ব্যক্তিদের জন্য রাখলে
**Private** বেছে নাও। এই প্যাকেজে README ও .gitignore আছে, তাই repository তৈরির
সময় নতুন README/.gitignore যোগ করার প্রয়োজন নেই। তারপর **Create repository** চাপো।

## ২. Source ZIP extract করে ফাইল আপলোড

1. `BongoScan_AI_GitHub_Ready.zip` download করে **Extract All** করো।
2. ভিতরের `bongoscan-ai` folder খোলো। এখানে `README.md`, `pipeline`, `assets`,
   `docs`, `examples`, `models`, `notebooks`, `results`, `scripts` থাকবে।
3. GitHub-এর খালি repository-তে **uploading an existing file** link ব্যবহার করো।
   আগে থেকেই ফাইল থাকলে **Add file → Upload files** ব্যবহার করো।
4. `bongoscan-ai` folder-এর **ভিতরের সব ফাইল ও folder** drag and drop করো।
   ZIP ফাইলটি শুধু আপলোড করলে README ও কোড repository-তে খুলে দেখা যাবে না।
5. `README.md` যেন repository-এর একদম root-এ থাকে। আরেকটি `bongoscan-ai/`
   subfolder-এর ভেতরে সবকিছু রেখে দিও না।
6. Commit message দাও:

```text
Add BongoScan AI source, demo evidence, and documentation
```

7. Upload সম্পূর্ণ হলে পেজে দেখানো commit/propose button দিয়ে পরিবর্তন জমা দাও।
   নতুন branch প্রস্তাব করলে সেটি merge করার পর default branch-এ README দেখা যাবে।

এই source প্যাকেজটি browser upload-এর জন্য রাখা হয়েছে: প্রতিটি ফাইল 25 MiB-এর
নিচে এবং মোট file count 100-এর নিচে। GitHub-এর browser upload সীমা 25 MiB/file
ও একবারে 100 files; নিয়ম বদলালে [official guide](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)
দেখবে। অনেক ফাইল reject হলে GitHub Desktop ব্যবহার করে folder-টি commit/push করা যায়।

## ৩. Trained weights আলাদা Release-এ রাখো

`BongoScan_AI_DEMO_Checkpoints.zip`-এ E1, E2 ও E3-এর trained model আছে।
এটি source upload পেজে দেওয়ার বদলে repository-এর **Releases** অংশে release asset
হিসেবে attach করতে পারো। এতে কোডের Git history-তে বড় model files জমবে না।

**Releases → Draft a new release** থেকে tag ও title দাও, তারপর binaries/attachments
অংশে checkpoint ZIP দাও। প্রস্তুত হলে **Publish release** চাপো।
[Official release guide](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)
অনুসরণ করতে পারো।

Suggested tag: `v2.2-demo`  
Suggested title: `BongoScan AI V2.2 — DEMO checkpoints`

Release description:

```text
Original 10-epoch DEMO checkpoints for E1 (YOLOv8n clean), E2 (YOLOv8s clean),
and E3 (YOLOv8s with synthetic-noise augmentation).

Extract the archive into the repository root so the .pt files are inside models/.
These are provisional course-demo weights, not FULL-study results.
Checksums and evidence details are included in the repository.
```

Release publish করার পর তার আসল download link README-এর weights অংশে যোগ করতে
পারো। প্যাকেজে এখন কোনো বানানো release link দেওয়া হয়নি।

নিজের laptop-এ demo চালাতে এই checkpoint ZIP-টি repository-এর root-এ extract
করবে; তারপর root README-এর installation ও run command অনুসরণ করবে।

## ৪. Repository সাজানো

About অংশে উপরের description এবং এই topics ব্যবহার করতে পারো:

```text
bengali bangla document-layout-analysis computer-vision deep-learning
yolov8 badlad gradio document-ai ocr-preprocessing
```

`ocr-preprocessing` topic উপযুক্ত: এই প্রজেক্ট crop দেয়, কিন্তু নিজে বাংলা text
transcription করে না।

## ৫. Upload শেষে দেখে নাও

- Root README ঠিকমতো দেখা যাচ্ছে এবং ছবিগুলো খুলছে।
- `pipeline/src/` ও notebook-গুলো repository-তে আছে।
- `models/checkpoints.json` আছে এবং release দিলে weights download হচ্ছে।
- Results-এ DEMO লেখা আছে; mAP-কে OCR accuracy বলা হয়নি।

মূল report ও slides এই source package-এ রাখা হয়নি। চাইলে পরে release asset হিসেবে
মূল ফাইলগুলো যোগ করা যাবে; README-এর বর্তমান ফলাফল সরাসরি supplied CSV থেকে নেওয়া।

এই প্যাকেজ প্রস্তুত করা হয়েছে; তোমার GitHub account-এ repository তৈরি বা publish
করা হয়নি।
