import arxiv
import main
import datetime

PAPER_ID = "2405.06811"

def test_specific_paper():
    print(f"Fetching paper {PAPER_ID}...")
    client = arxiv.Client()
    search = arxiv.Search(id_list=[PAPER_ID])
    
    paper = None
    for result in client.results(search):
        paper = {
            "title": result.title,
            "authors": [a.name for a in result.authors],
            "summary": result.summary,
            "published": result.published,
            "pdf_url": result.pdf_url,
            "entry_id": result.entry_id
        }
        break
    
    if not paper:
        print("Paper not found.")
        return

    print(f"Found paper: {paper['title']}")
    
    print("Summarizing...")
    summary = main.summarize_paper(paper)
    
    if summary:
        print("Summary generated:")
        print(summary)
        
        print("\nSending email...")
        print("\nSending email...")
        full_summary = f"<html><body><h1>Test Paper Summary ({datetime.date.today()})</h1>{summary}</body></html>"
        if main.send_email(full_summary):
            print("Test email sent successfully.")
        else:
            print("Failed to send test email.")
    else:
        print("Failed to generate summary.")

if __name__ == "__main__":
    test_specific_paper()
