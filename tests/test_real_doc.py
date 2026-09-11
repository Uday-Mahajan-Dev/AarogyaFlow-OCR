import sys
import json
from pathlib import Path

# Add project root to path
sys.path.insert(2, str(Path(__file__).resolve().parent.parent))

from ocr_pipeline import process_document

def test_file(file_path: str):
    path = Path(file_path)
    if not path.exists():
        print(f"❌ Error: File not found at '{file_path}'")
        return

    print(f"\n=======================================================")
    print(f"  Processing Real Document: {path.name}")
    print(f"=======================================================")

    with open(path, "rb") as f:
        file_bytes = f.read()

    # Run the full processing pipeline
    result = process_document(
        file_bytes=file_bytes,
        filename=path.name,
        doc_type="auto"
    )

    # 1. Print quick summary to Console
    print("\n--- 🩺 CONSOLE SUMMARY ---")
    print(f"• Document Type : {result.get('document_type').upper()}")
    print(f"• Extraction Met: {result.get('extraction_method')}")
    print(f"• Text Mode     : {result.get('text_type').upper()}")
    print(f"• Patient Name  : {result.get('patient_name')}")
    print(f"• Report Date   : {result.get('date')}")
    
    if result.get("medications"):
        print(f"• Medications   : {len(result['medications'])} items extracted & normalized.")
    if result.get("lab_results"):
        print(f"• Lab Results   : {len(result['lab_results'])} tests parsed & flagged.")
    if result.get("safety_flags"):
        print(f"• Safety Warnings: {len(result['safety_flags'])} issues found.")

    # 2. Setup the "Extracted" Output Folder
    project_root = Path(__file__).resolve().parent.parent
    extracted_dir = project_root / "Extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)

    # Output file name formatting: input_name_extracted.json
    output_filename = f"{path.stem}_extracted.json"
    output_path = extracted_dir / output_filename

    # 3. Save Structured JSON output
    with open(output_path, "w", encoding="utf-8") as out_f:
        json.dump(result, out_f, indent=2, ensure_ascii=False)

    print(f"\n=======================================================")
    print(f"💾 SUCCESS: Structured JSON saved to:")
    print(f"   📂 Extracted/{output_filename}")
    print(f"=======================================================")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_file(sys.argv[1])
    else:
        # Scan tests/sample_docs/ folder
        sample_folder = Path(__file__).resolve().parent / "sample_docs"
        files = list(sample_folder.glob("*.*"))
        if files:
            print(f"Found {len(files)} sample file(s) in tests/sample_docs/.\n")
            for f in files:
                test_file(str(f))
        else:
            print("ℹ️ No file path provided and 'tests/sample_docs/' is empty.")
            print("\nHow to test:")
            print("Put any medical PDF or Image in 'tests/sample_docs/' and run:")
            print("python tests/test_real_doc.py")