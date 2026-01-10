import smtplib
import logging
import yaml
import time
from email.mime.text import MIMEText
from tenacity import retry, stop_after_attempt, wait_exponential

logging.basicConfig(
    filename='email_error.log',
    level=logging.ERROR,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

with open('config.yml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)
    email_config = config['email']

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def send_email(message):
    msg = MIMEText(message, 'plain', 'utf-8')
    msg['Subject'] = email_config['subject']
    msg['From'] = email_config['sender']
    msg['To'] = email_config['receiver']
    
    try:
        time.sleep(3)
        smtp = smtplib.SMTP_SSL(
            email_config['mail_host']
        )
        smtp.login(
            email_config['mail_user'],
            email_config['mail_pass']
        )
        smtp.sendmail(
            email_config['sender'],
            [email_config['receiver']],
            msg.as_string()
        )
        smtp.quit()
    except smtplib.SMTPException as e:
        logging.error(f'Fail to send email: {str(e)}')
        raise

if __name__ == '__main__':
    msg = f"""
Hello,

This is a test email.
Please ignore this email.

Thank you!
"""
    try:
        send_email(msg)
        logging.info(f"Successed")
    except Exception as e:
        logging.error(f'Fail to send email:\n{str(e)}')

