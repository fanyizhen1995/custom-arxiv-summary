import unittest
from unittest.mock import patch, MagicMock
import sys
import datetime
import os

# Mock modules BEFORE importing main
sys.modules['openai'] = MagicMock()
# We can also mock arxiv if installation fails, but let's try to use the real one if possible.
# If arxiv is not installed, we mock it too.
try:
    import arxiv
except ImportError:
    sys.modules['arxiv'] = MagicMock()

import main

class TestDailyPaperPush(unittest.TestCase):

    @patch('main.arxiv.Client')
    @patch('main.arxiv.Search')
    def test_fetch_papers(self, mock_search, mock_client):
        # Mock arXiv client and search results
        mock_result = MagicMock()
        mock_result.title = "Test Paper"
        mock_result.authors = [MagicMock(name="Author 1"), MagicMock(name="Author 2")]
        mock_result.summary = "This is a test summary."
        mock_result.published = datetime.datetime.now(datetime.timezone.utc)
        mock_result.pdf_url = "http://example.com/pdf"
        mock_result.entry_id = "12345"

        mock_client_instance = mock_client.return_value
        mock_client_instance.results.return_value = [mock_result]

        papers = main.fetch_papers()
        self.assertEqual(len(papers), 1)
        self.assertEqual(papers[0]['title'], "Test Paper")

    @patch('main.download_and_parse_pdf')
    @patch('main.OpenAI')
    def test_summarize_paper(self, mock_openai, mock_download_pdf):
        # Mock download_and_parse_pdf to return some text
        mock_download_pdf.return_value = "Full paper text content..."
        
        # Mock OpenAI response
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "<html>Summary</html>"
        mock_client.chat.completions.create.return_value = mock_response

        with patch.dict(os.environ, {"LLM_API_KEY": "fake_key"}):
            paper = {
                "title": "Test Paper",
                "authors": ["Author A"],
                "summary": "Abstract",
                "published": datetime.datetime.now(),
                "pdf_url": "http://example.com/test.pdf",
                "entry_id": "123"
            }
            
            summary = main.summarize_paper(paper)
            self.assertIn("<html>Summary</html>", summary)
            mock_download_pdf.assert_called_with("http://example.com/test.pdf")

    @patch('main.smtplib.SMTP')
    def test_send_email(self, mock_smtp):
        # Mock SMTP
        with patch.dict(os.environ, {
            "EMAIL_SENDER": "sender@example.com",
            "EMAIL_PASSWORD": "pass",
            "EMAIL_RECEIVER": "receiver@example.com",
            "SMTP_PORT": "587"
        }):
            main.send_email("Test Content")
            mock_smtp.assert_called()

    @patch('main.smtplib.SMTP_SSL')
    def test_send_email_ssl(self, mock_smtp_ssl):
        # Mock SMTP SSL
        with patch.dict(os.environ, {
            "EMAIL_SENDER": "sender@example.com",
            "EMAIL_PASSWORD": "pass",
            "EMAIL_RECEIVER": "receiver@example.com",
            "SMTP_PORT": "465"
        }):
            main.send_email("Test Content")
            mock_smtp_ssl.assert_called()

    @patch('main.smtplib.SMTP_SSL')
    def test_send_email_empty_port(self, mock_smtp_ssl):
        # Mock SMTP SSL with empty PORT env var
        with patch.dict(os.environ, {
            "EMAIL_SENDER": "sender@example.com",
            "EMAIL_PASSWORD": "pass",
            "EMAIL_RECEIVER": "receiver@example.com",
            "SMTP_PORT": ""
        }):
            main.send_email("Test Content")
            # Should default to 465 and use SSL
            mock_smtp_ssl.assert_called_with('smtp.163.com', 465)

    @patch('main.smtplib.SMTP_SSL')
    def test_send_email_empty_server(self, mock_smtp_ssl):
        # Mock SMTP SSL with empty SERVER env var
        with patch.dict(os.environ, {
            "EMAIL_SENDER": "sender@example.com",
            "EMAIL_PASSWORD": "pass",
            "EMAIL_RECEIVER": "receiver@example.com",
            "SMTP_SERVER": ""
        }):
            main.send_email("Test Content")
            # Should default to smtp.163.com
            mock_smtp_ssl.assert_called_with('smtp.163.com', 465)

    @patch('main.save_cache')
    @patch('main.load_cache')
    @patch('main.send_email')
    @patch('main.summarize_paper')
    @patch('main.fetch_papers')
    def test_caching(self, mock_fetch, mock_summarize, mock_send, mock_load, mock_save):
        # Setup
        mock_fetch.return_value = [
            {'entry_id': '1', 'title': 'Paper 1'},
            {'entry_id': '2', 'title': 'Paper 2'}
        ]
        mock_load.return_value = {'1'} # Paper 1 is already processed
        mock_summarize.return_value = "Summary"
        mock_send.return_value = True

        # Run
        main.main()

        # Verify
        # Should only summarize Paper 2
        mock_summarize.assert_called_once()
        self.assertEqual(mock_summarize.call_args[0][0]['title'], 'Paper 2')
        
        # Should save updated cache with both IDs
        mock_save.assert_called_once()
        saved_ids = mock_save.call_args[0][0]
        self.assertIn('1', saved_ids)
        self.assertIn('2', saved_ids)

if __name__ == '__main__':
    unittest.main()
