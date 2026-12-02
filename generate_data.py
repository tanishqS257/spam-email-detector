"""
Generate a labelled email dataset (spam / ham) for training.

Run:    python generate_data.py
Output: data/emails.csv  (columns: label, text)
"""
import csv
import os
import random

random.seed(42)
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "data", "emails.csv")
TARGET_PER_CLASS = 700

SPAM_TEMPLATES = [
    "Congratulations! You have won a {prize}. Click here to claim now: {url}",
    "URGENT: Your {bank} account has been suspended. Verify your details immediately at {url}",
    "Make ${amt} per week working from home. No experience needed! Reply YES to start.",
    "You have been selected for a free {prize}. Act now, offer expires today!",
    "Limited time offer!!! Buy {drug} online cheap, no prescription needed. {url}",
    "Dear winner, your lottery ticket worth ${amt} has been approved. Send your bank info to claim.",
    "Hot singles in your area want to meet you tonight! {url}",
    "Get rich quick with this one simple trick. Guaranteed returns of {pct}% monthly!",
    "Your PayPal password expires in 24 hours. Log in now to avoid closure: {url}",
    "FREE gift card worth ${amt}! Only {n} left. Claim before midnight {url}",
    "Lose {n} pounds in {n2} days with this miracle pill. Order now, 100% risk free!",
    "Final notice: unpaid invoice of ${amt}. Download the attached file to see details.",
    "Congratulations winner!!! Your email was randomly selected for a ${amt} cash prize.",
    "Earn money fast from crypto investing. Join our VIP group now, limited spots!!!",
    "IRS notice: you are owed a tax refund of ${amt}. Submit your SSN to receive it.",
    "Cheap loans approved instantly, no credit check. Apply now at {url}",
    "Your package could not be delivered. Pay the small fee here: {url}",
    "Act NOW! Exclusive deal on {prize}, {pct} percent off today only.",
    "Dear friend, I am a prince and need your help transferring ${amt}. Reply with your account details.",
    "Your Netflix subscription has expired. Update your payment information immediately {url}",
    "Double your income with our proven system. Click {url} to start earning today!!!",
    "Verify your identity now or your {bank} card will be blocked. Enter your PIN at {url}",
    "You are pre-approved for a ${amt} credit card. No annual fee, act fast!",
]

HAM_TEMPLATES = [
    "Hi {name}, are we still meeting for {meal} tomorrow at {time}?",
    "Please find attached the {doc} for the project review. Let me know your comments.",
    "Reminder: team meeting moved to {time} in conference room {room}.",
    "Thanks for your help with the {doc} yesterday. It really made a difference.",
    "Hey {name}, can you send me the notes from the {course} lecture?",
    "Your order #{ordn} has shipped and should arrive by {day}.",
    "Can we reschedule our call to {day}? I have a conflict on the original date.",
    "Happy birthday {name}! Hope you have a great day with family.",
    "The quarterly report is ready for review. Please check section {n} before Friday.",
    "Attached is the invoice for last month's services. Payment is due in 30 days.",
    "Did you see the game last night? What a finish!",
    "Lunch at {meal} on {day}? Let me know what works for you.",
    "Following up on our discussion about the {doc}. Could you share an update?",
    "Your appointment with Dr. {name} is confirmed for {day} at {time}.",
    "Can you review my pull request when you get a chance? No rush.",
    "Mom says dinner is at 7 on Sunday. Bring the dessert if you can.",
    "Welcome to the {course} course! The syllabus is posted on the portal.",
    "Here are the photos from the trip last weekend. Let me know which ones you like.",
    "Just checking in to see how the move went. Call me when you have a minute.",
    "The library book you requested is ready for pickup at the front desk.",
    "Good morning team, the sprint demo is on {day} at {time}. Please prepare your slides.",
    "Hi {name}, I have updated the {doc} with your suggestions. Take a look when free.",
]

FILLERS = {
    "prize": ["iPhone 15", "$1000 Amazon gift card", "Samsung Galaxy S24", "all-expenses-paid trip to Dubai",
              "new MacBook Pro", "cruise for two", "luxury car"],
    "bank": ["Chase", "Bank of America", "HDFC", "SBI", "Wells Fargo", "ICICI"],
    "url": ["http://bit.ly/claim-now", "http://secure-verify-login.top", "http://free-rewards.xyz/win",
            "https://tinyurl.com/x9k2prize", "http://account-check.info/login"],
    "amt": ["500", "2,500", "10,000", "50,000", "1,000,000"],
    "drug": ["Viagra", "Xanax", "weight loss pills", "cheap meds"],
    "pct": ["30", "45", "80", "120"],
    "n": ["3", "5", "7", "12"],
    "n2": ["7", "10", "14"],
    "name": ["Rahul", "Priya", "John", "Sarah", "Amit", "Maria", "Dave", "Neha"],
    "meal": ["lunch", "dinner", "coffee", "breakfast"],
    "time": ["10 AM", "2:30 PM", "6 PM", "9 AM"],
    "doc": ["budget document", "design draft", "project proposal", "contract draft"],
    "room": ["B-204", "3A", "Room 12"],
    "course": ["Machine Learning", "Statistics", "Database Systems"],
    "ordn": ["48213", "77120", "90455"],
    "day": ["Monday", "Tuesday", "Thursday", "Friday", "Saturday"],
}

SPAM_PREFIX = ["", "", "", "*** ", "[Action Required] ", "Re: "]
SPAM_SUFFIX = ["", "", " Regards, Team", " Reply STOP to unsubscribe", " !!!"]
HAM_PREFIX = ["", "", "", "Re: ", "Fwd: "]
HAM_SUFFIX = ["", "", " Thanks!", " - Sent from my phone", " Best, Ravi", " Cheers"]


NEUTRAL = [
    "Let me know what you think.", "Please see below.", "Thanks in advance.",
    "Hope you are doing well.", "Talk soon.", "Sorry for the late reply.",
    "Let's catch up this week.", "Ping me if anything is unclear.",
]
# Legitimate emails that use words often seen in spam, and spam that sounds normal.
TRICKY_HAM = [
    "Your free parking pass for the campus event is attached.",
    "Reminder: the limited seats for the workshop are filling up, please register.",
    "Congratulations on your promotion! The team celebration is on Friday.",
    "Your bank statement for last month is now available in your online account.",
    "Please verify the shipping address for your order before it leaves the warehouse.",
    "Special discount on textbooks at the campus store this week, come by if interested.",
]
TRICKY_SPAM = [
    "Hi, just checking if you are free to talk about the project this week.",
    "Quick question: can you send me the invoice copy when you get a moment?",
    "Your account statement is ready. Please review it in the portal at your convenience.",
    "Hello, I wanted to follow up on the meeting notes from yesterday.",
]


def make_samples(templates, prefixes, suffixes, target, tricky=(), tricky_rate=0.08):
    seen, rows = set(), []
    attempts = 0
    while len(rows) < target and attempts < 200000:
        attempts += 1
        values = {k: random.choice(v) for k, v in FILLERS.items()}
        text = random.choice(templates).format(**values)
        text = random.choice(prefixes) + text + random.choice(suffixes)
        if random.random() < 0.3:           # add neutral filler sentences
            text = text + " " + random.choice(NEUTRAL)
        if tricky and random.random() < tricky_rate:
            text = random.choice(tricky) + " " + text
        if random.random() < 0.15:          # some variety in capitalisation
            text = text.upper() if random.random() < 0.5 else text.lower()
        if text not in seen:
            seen.add(text)
            rows.append(text)
    return rows


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    spam = make_samples(SPAM_TEMPLATES, SPAM_PREFIX, SPAM_SUFFIX, TARGET_PER_CLASS, TRICKY_SPAM)
    ham = make_samples(HAM_TEMPLATES, HAM_PREFIX, HAM_SUFFIX, TARGET_PER_CLASS, TRICKY_HAM)
    rows = [("spam", t) for t in spam] + [("ham", t) for t in ham]
    random.shuffle(rows)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "text"])
        w.writerows(rows)
    print(f"Saved {len(rows)} emails to {OUT}  (spam={len(spam)}, ham={len(ham)})")


if __name__ == "__main__":
    main()
