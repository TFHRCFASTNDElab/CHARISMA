# CHARISMA

Collaborative Highway Asset Research: Integrated Sensor-Modeling Application (CHARISMA) is a collaborative platform for collaborative analysis and visualization of NDE and other infrastructure data and the fusion of sensor data with digital twin models. The latest advancements in NDE technologies have shown improved accuracy and efficiency, in implementing these technologies and this provides opportunities for improvement in existing analysis and visualization methods. CHARISMA aims to utilize NDE data and advanced data fusion techniques generated using Machine Learning, Deep Learning, and Artificial Intelligence to improve defect detection and diagnosis. This open-source platform will enable the codes to be easily shared and integrated into industry research and help foster the integration of asset inspection, management, and project delivery data for better asset management decision-making and facilitating stakeholder collaboration and participation to advance NDT/E and BIM research.

Please visit our user guide for a detailed explanation:

[**CHARISMA User Guide**](https://tfhrcfastndelab.github.io/CHARISMA/)

---

## How to Contribute

We welcome contributions of NDE data analysis algorithms, machine learning models, and datasets from external researchers, universities, and industry partners. To ensure ease of access and code reproducibility, all projects are hosted in isolated directories within our library.

Choose whichever contribution method fits your comfort level with GitHub:

---

### Method 1: Email Submission (No Git Required)

If you prefer to avoid Git or GitHub workflows, you can submit your project directly via email:

1. **Download Starter Template:** Download the `contributions/submission_template/` directory from this repository.
2. **Populate Your Files:** Fill out the template files with your project details:
   * Main documentation (`README.md`, `CITATION.cff`, `LICENSE`)
   * Environment requirements (`environment.yml`)
   * Code & scripts (`code/main.py` or `code/main.ipynb`)
   * Sample data and model files (`data/`, `models/`)
3. **Zip and Send:** Compress your completed project folder into a `.zip` file and email it to **[hoda.azari@dot.gov]** with the subject line `[CHARISMA Submission] Project Name`.
4. **Lab Verification & Publishing:** The lab team will test your code, verify dependencies, and publish the project to the repository on your behalf while giving you full author attribution.

---

### Method 2: GitHub Fork & Pull Request Workflow

If you prefer using GitHub's native submission system:

1. **Notify the Lab (Issue):** Open a [New Submission Issue](../../issues/new) titled `New Submission: [Your Project Name]`. Briefly describe your NDE technology and target structure.
2. **Lab Directory Creation:** Lab maintainers will generate your dedicated, isolated subfolder under `contributions/your_project_name/` pre-populated with starter files.
3. **Fork & Populate:** 
   * Fork this repository to your personal GitHub account.
   * Navigate to your assigned subfolder in your fork (`contributions/your_project_name/`).
   * Populate your scripts, models, and datasets directly into your fork (using either standard Git commands or browser-based drag-and-drop file upload).
4. **Submit Pull Request:** Open a Pull Request (PR) back to our main repository. Automated checks will execute your script against your sample data, and maintainers will review and merge your contribution into the library.

