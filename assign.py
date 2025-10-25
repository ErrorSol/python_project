import fitz  
import pandas as pd
import ollama
import io
import csv
import re

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    page_texts = []
    print(f"Opening PDF: {pdf_path}")
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        page_texts.append(page.get_text())
    doc.close()
    print(f"Successfully extracted text from {len(page_texts)} pages.")
    return page_texts

# This is the prompt that instructs the LLM
prompt_template = """
You are an expert data extraction assistant. Your task is to extract entities and relations from the provided text.

The entities to extract are:
- 'PAN': A Permanent Account Number (e.g., AAACM9185B, AAECA1487G).
- 'Organisation': The name of a company or organization (e.g., MAHESHWARI FINANCIAL SERVICES PVT. LTD.).
- 'Name': The name of a person (e.g., PREMLAL ROY).

The relation to extract is:
- 'PAN_Of': This relation connects a 'PAN' entity to the 'Name' or 'Organisation' it belongs to.

From the text below, extract all 'PAN_Of' relationships. Format your output as a CSV string with three columns: 'Entity_PAN', 'Relation', 'Entity_Name_Or_Org'.

Follow this example:
AAUFM6247N,PAN_Of,Mr. Agarwal

Only output the CSV data. Do not include any other explanations, headers, or introductory text. Pay close attention to the tables, as they contain most of the required data.

Here is the text to analyze:
---
{text_to_analyze}
---
"""

def process_text_with_llm(text_chunk):
    """Sends text to the Ollama LLM and gets the extraction."""
    
    # Format the prompt with the text from one PDF page
    prompt = prompt_template.format(text_to_analyze=text_chunk)
    try:
        response = ollama.chat(
            model='mistral:7b',  # Make sure you have pulled this model in Ollama
            messages=[{'role': 'user', 'content': prompt}]
        )
        # The LLM's response is a string, hopefully in CSV format
        return response['message']['content']
    except Exception as e:
        print(f"Error communicating with Ollama: {e}")
        return None

def validate_pan(pan_string):
    """Uses regex to validate the format of a PAN."""
    # A simple PAN regex: 5 letters, 4 numbers, 1 letter.
    pan_regex = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]{1}$")
    return pan_regex.match(pan_string)

def main():
    """Main function to run the extraction and save the CSV."""
    
    pdf_file = "llm.pdf"
    all_page_texts = extract_text_from_pdf(pdf_file)
    
    all_extractions = []
    
    print("\nStarting extraction with Mistral 7B via Ollama...")
    print("This may take a few minutes depending on your computer.")

    # Loop over each page's text
    for i, page_text in enumerate(all_page_texts):
        # We only care about pages with the PAN tables (pages 1, 2, 3)
        if i < 3:
            print(f"Processing page {i+1}/{len(all_page_texts)}...")
            
            llm_output = process_text_with_llm(page_text)
            
            if llm_output:
                f = io.StringIO(llm_output)
                reader = csv.reader(f)
                
                page_row_count = 0
                for row in reader:
                    # Basic validation to ensure the row has 3 columns and a valid PAN format
                    if len(row) == 3 and validate_pan(row[0].strip()):
                        all_extractions.append([col.strip() for col in row])
                        page_row_count += 1
                    else:
                        print(f"  > Discarded invalid row: {row}")
                print(f"  > Extracted {page_row_count} valid relations from page {i+1}.")

    print("\nExtraction complete.")
    
    # --- Save to CSV ---
    if not all_extractions:
        print("No data was extracted. Exiting.")
        return

    # Convert the list of results into a Pandas DataFrame
    columns = ["Entity (PAN)", "Relation", "Entity (Person/Org)"]
    df = pd.DataFrame(all_extractions, columns=columns)

    initial_count = len(df)
    df = df.drop_duplicates()
    duplicates_removed = initial_count - len(df)

    output_filename = "extraction_results.csv"
    df.to_csv(output_filename, index=False)

    print(f"\n--- Results ---")
    print(f"Removed {duplicates_removed} duplicate entries.")
    print(f"Successfully saved {len(df)} unique relations to {output_filename}")

if __name__ == "__main__":
    main()