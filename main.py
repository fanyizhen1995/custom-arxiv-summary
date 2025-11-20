import os
import datetime
import time
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import arxiv
from openai import OpenAI

import json
import requests
import io
from pypdf import PdfReader

# Configuration
KEYWORDS = ["AI Infra", "Computer Networks", "Virtualization", "Training", "Inference"]
MAX_RESULTS = 10  # Fetch a few more to filter
DAYS_BACK = 1
CACHE_FILE = "processed_papers.json"

def load_cache():
    """Loads the set of processed paper IDs."""
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'r') as f:
                return set(json.load(f))
        except json.JSONDecodeError:
            return set()
    return set()

def save_cache(processed_ids):
    """Saves the set of processed paper IDs."""
    with open(CACHE_FILE, 'w') as f:
        json.dump(list(processed_ids), f)

def fetch_papers():
    """Fetches papers from arXiv based on keywords."""
    papers = []
    client = arxiv.Client()
    
    # Calculate the date range
    end_date = datetime.datetime.now(datetime.timezone.utc)
    start_date = end_date - datetime.timedelta(days=DAYS_BACK)

    for keyword in KEYWORDS:
        print(f"Searching for: {keyword}")
        search = arxiv.Search(
            query=keyword,
            max_results=MAX_RESULTS,
            sort_by=arxiv.SortCriterion.SubmittedDate
        )
        
        max_retries = 3
        base_delay = 5
        
        for attempt in range(max_retries):
            try:
                # Convert generator to list to trigger the API call immediately
                results = list(client.results(search))
                
                for result in results:
                    # Filter by date (approximate, as arXiv updates can be delayed)
                    if result.published >= start_date:
                         papers.append({
                            "title": result.title,
                            "authors": [a.name for a in result.authors],
                            "summary": result.summary,
                            "published": result.published,
                            "pdf_url": result.pdf_url,
                            "entry_id": result.entry_id
                        })
                # If successful, break the retry loop
                break
            except Exception as e:
                if "429" in str(e) or "503" in str(e):
                    wait_time = base_delay * (2 ** attempt)
                    print(f"Rate limit hit for {keyword}. Retrying in {wait_time}s... (Attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"Error fetching papers for {keyword}: {e}")
                    break
        else:
            print(f"Failed to fetch papers for {keyword} after {max_retries} attempts.")
        
        # Sleep between keywords to be polite
        time.sleep(5)
    
    # Deduplicate based on entry_id
    unique_papers = {p['entry_id']: p for p in papers}.values()
    return list(unique_papers)

def download_and_parse_pdf(pdf_url):
    """Downloads and extracts text from a PDF URL."""
    try:
        # arXiv PDF links often redirect, so we use requests to follow them
        # Also, replace 'http' with 'https' just in case
        if pdf_url.startswith("http://"):
            pdf_url = pdf_url.replace("http://", "https://")
            
        # Append .pdf if missing (arXiv API sometimes gives abstract link as pdf_url, though usually it's correct)
        # Actually, arXiv API result.pdf_url usually points to the PDF.
        
        print(f"Downloading PDF: {pdf_url}")
        response = requests.get(pdf_url, timeout=30)
        response.raise_for_status()
        
        with io.BytesIO(response.content) as f:
            reader = PdfReader(f)
            text = ""
            # Read first 10 pages to avoid too much token usage, usually enough for intro + conclusion + key facts
            # Or maybe read all? DeepSeek has large context. Let's try reading up to 20 pages.
            max_pages = 20
            for i, page in enumerate(reader.pages):
                if i >= max_pages:
                    break
                text += page.extract_text() + "\n"
        return text
    except Exception as e:
        print(f"Error downloading/parsing PDF {pdf_url}: {e}")
        return None

def summarize_paper(paper):
    """Summarizes a paper using an LLM."""
    api_key = os.environ.get("LLM_API_KEY")
    base_url = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")
    
    if not api_key:
        print("Error: LLM_API_KEY not found.")
        return None

    client = OpenAI(api_key=api_key, base_url=base_url)
    
    # Try to get full text
    full_text = download_and_parse_pdf(paper['pdf_url'])
    
    if full_text:
        content_to_summarize = f"Full Paper Text (First 20 pages):\n{full_text}"
    else:
        print(f"Using abstract only for {paper['title']}")
        content_to_summarize = f"Abstract: {paper['summary']}"

    prompt = f"""
    Please summarize the following academic paper.
    
    Title: {paper['title']}
    Authors: {', '.join(paper['authors'])}
    {content_to_summarize}
    
    Output the summary in the following HTML format. Do not use Markdown. Use simple, clean HTML tags.
    
    <div style="margin-bottom: 30px; border-bottom: 1px solid #ccc; padding-bottom: 20px;">
        <h2 style="color: #2c3e50;">{paper['title']}</h2>
        <p><strong>Authors:</strong> {', '.join(paper['authors'])}</p>
        <p><strong>Published:</strong> {paper['published'].strftime('%Y-%m-%d')}</p>
        <p><strong>Link:</strong> <a href="{paper['pdf_url']}">PDF</a></p>
        
        <h3 style="color: #34495e;">Abstract (CN)</h3>
        <p><Translate the abstract to Chinese></p>
        
        <h3 style="color: #34495e;">Abstract (EN)</h3>
        <p><Original Abstract></p>
        
        <h3 style="color: #34495e;">Core Contribution</h3>
        <p><What did the paper do and what problem did it solve?></p>
        
        <h3 style="color: #34495e;">Key Facts/Citations (CN)</h3>
        <p><Important facts or cases cited in the paper, translated to Chinese. Based on the full paper content if available.></p>
    </div>
    """
    
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "You are a helpful research assistant. You output valid HTML."},
                {"role": "user", "content": prompt}
            ],
            stream=False
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error summarizing paper {paper['title']}: {e}")
        return None

def send_email(content):
    """Sends the summarized content via email."""
    sender_email = os.environ.get("EMAIL_SENDER")
    sender_password = os.environ.get("EMAIL_PASSWORD")
    receiver_email = os.environ.get("EMAIL_RECEIVER")
    smtp_server_str = os.environ.get("SMTP_SERVER")
    if smtp_server_str and smtp_server_str.strip():
        smtp_server = smtp_server_str
    else:
        smtp_server = "smtp.163.com"
    
    smtp_port_str = os.environ.get("SMTP_PORT")
    if smtp_port_str and smtp_port_str.strip():
        smtp_port = int(smtp_port_str)
    else:
        smtp_port = 465

    if not all([sender_email, sender_password, receiver_email]):
        print("Error: Email credentials not fully configured.")
        return False

    msg = MIMEMultipart()
    msg['From'] = sender_email
    msg['To'] = receiver_email
    msg['Subject'] = f"Daily Paper Summary - {datetime.date.today()}"

    # Attach HTML content
    msg.attach(MIMEText(content, 'html'))

    try:
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_server, smtp_port) as server:
                server.login(sender_email, sender_password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(smtp_server, smtp_port) as server:
                server.starttls()
                server.login(sender_email, sender_password)
                server.send_message(msg)
        print("Email sent successfully.")
        return True
    except Exception as e:
        print(f"Error sending email: {e}")
        return False

def main():
    print("Fetching papers...")
    papers = fetch_papers()
    print(f"Found {len(papers)} papers.")

    if not papers:
        print("No new papers found today.")
        return

    processed_ids = load_cache()
    new_papers = [p for p in papers if p['entry_id'] not in processed_ids]
    
    print(f"Found {len(new_papers)} new papers (not in cache).")

    if not new_papers:
        print("No new papers to summarize.")
        return

    full_summary = f"<html><body><h1>Daily Paper Summary ({datetime.date.today()})</h1>"
    successful_ids = []

    for paper in new_papers:
        print(f"Summarizing: {paper['title']}")
        summary = summarize_paper(paper)
        if summary:
            full_summary += summary
            successful_ids.append(paper['entry_id'])
    
    full_summary += "</body></html>"
    
    if successful_ids:
        print("Sending email...")
        if send_email(full_summary):
            # Only update cache if email sent successfully
            processed_ids.update(successful_ids)
            save_cache(processed_ids)
            print("Cache updated.")
    else:
        print("No summaries generated.")

if __name__ == "__main__":
    main()
