# Customizing This Project for Any College

This template uses **Amity University Bengaluru** as its example campus, and you can adapt it to any college or university in under 15 minutes.

## 1. Replace the Knowledge Base

Edit or replace the Markdown files inside `data/knowledge_base/`:
- Use clear `#` and `##` headings—the chunker splits documents by section and preserves heading breadcrumbs in citations.
- Recommended files:
  - `01_university_overview.md` (location, history, accreditation, contacts)
  - `02_schools_and_programs.md` (departments, UG/PG/PhD degrees, specializations)
  - `03_admissions_and_scholarships.md` (eligibility, entrance exams, deadlines, scholarships)
  - `04_campus_facilities_and_hostels.md` (labs, library, hostels, sports)
  - `05_placements_and_student_life.md` (placements, clubs, events)
  - `06_faqs.md` (common student questions)

## 2. Update the Campus Name

In `.env`:
```env
COLLEGE_NAME=Your University Name
```

Also update the title and sample prompt buttons in `web/index.html` and `web/app.js`.

## 3. Update the Fine-Tuning Dataset (Optional)

Replace `data/finetune/amity_qa.jsonl` with JSONL lines following the format:

```json
{"instruction": "Where is <College> located?", "input": "", "output": "...", "category": "overview"}
```

Then run:
```bash
python training/prepare_dataset.py --input data/finetune/your_college_qa.jsonl --output-dir data/finetune/splits
```
