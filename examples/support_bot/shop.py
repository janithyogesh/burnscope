"""A made-up bookshop for the example agent: help articles, orders and a staff handbook.

Everything here is invented. The handbook is deliberately long (several thousand
tokens), as many real support bots paste a whole handbook into their system prompt.
"""

import json
import re

SHOP = "Lantern Lane Books"

ARTICLES = {
    "returns": (
        "Returns and refunds",
        "Books can be returned within 30 days of delivery, in the condition they arrived. "
        "Refunds go back to the original payment method within 5 working days. Items "
        "bought with a gift card are refunded to the same gift card, not as cash. Signed "
        "editions and opened puzzle sets cannot be returned unless they are faulty.",
    ),
    "damaged": (
        "Damaged or faulty items",
        "If a book arrives damaged (torn cover, water damage, missing pages), report it "
        "within 7 days of delivery with a photo of the damage. We send a free replacement "
        "by express post, or a full refund if the book is out of stock. You do not need "
        "to send the damaged copy back.",
    ),
    "gift-cards": (
        "Gift cards",
        "Gift cards never expire and can be used online and in every branch. The balance "
        "is shown on the card's page. Lost gift cards can be blocked and reissued if you "
        "have the card number. Gift cards cannot be exchanged for cash.",
    ),
    "shipping": (
        "Shipping and delivery",
        "Standard delivery takes 3 to 5 working days and costs 4 dollars, free on orders "
        "over 40 dollars. Express delivery takes 1 working day and costs 9 dollars. Each "
        "shipped order has a tracking number from the carrier.",
    ),
    "late-orders": (
        "Late orders",
        "If an order has not arrived 3 working days after its expected delivery date, "
        "contact us with the order number. We open a trace with the carrier and send a "
        "replacement if it is not found within 5 working days.",
    ),
    "preorders": (
        "Pre-orders",
        "Pre-ordered books are charged when they ship and arrive on or soon after release "
        "day. You can cancel a pre-order at any time before it ships.",
    ),
    "ebooks": (
        "Ebooks",
        "Ebooks are delivered by email as a download link that works 5 times. Ebooks "
        "cannot be returned once downloaded, unless the file is faulty.",
    ),
    "loyalty": (
        "Lantern points",
        "Members earn 1 point per dollar spent. 100 points give 5 dollars off. Points "
        "expire 24 months after they were earned.",
    ),
}

ORDERS = {
    "1042": {
        "status": "shipped",
        "shipped_on": "December 12",
        "expected_delivery": "December 18",
        "carrier": "Swift Parcel",
        "tracking": "SP-77120458",
        "items": ["The Salt Road (paperback)"],
        "paid_with": "card",
    },
    "1077": {
        "status": "delivered",
        "delivered_on": "December 10",
        "items": ["A Field Guide to Moths (hardback)"],
        "paid_with": "card",
    },
    "1093": {
        "status": "delivered",
        "delivered_on": "December 8",
        "items": ["Winter Recipes (hardback)"],
        "paid_with": "gift card",
    },
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_help",
            "description": "Search the shop's help centre. Returns the best matching articles.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to look for"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up an order by its number: status, dates, items, payment.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "e.g. 1042"}},
                "required": ["order_id"],
            },
        },
    },
]


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def search_help(query: str) -> str:
    """The two articles sharing the most words with the query."""
    wanted = _words(query)
    scored = sorted(
        ARTICLES.values(),
        key=lambda article: len(wanted & _words(article[0] + " " + article[1])),
        reverse=True,
    )
    return "\n\n".join(f"# {title}\n{body}" for title, body in scored[:2])


def lookup_order(order_id: str) -> str:
    """The order as JSON, or a not-found message."""
    order = ORDERS.get(re.sub(r"\D", "", order_id))
    if order is None:
        return f"No order found with number {order_id!r}."
    return json.dumps(order)


def run_tool(name: str, arguments: str) -> str:
    """Run a tool call from the model. Bad calls return an error text, not an exception."""
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return f"Error: arguments are not valid JSON: {arguments!r}"
    if name == "search_help":
        return search_help(str(args.get("query", "")))
    if name == "lookup_order":
        return lookup_order(str(args.get("order_id", "")))
    return f"Error: unknown tool {name!r}."


# --- the long staff handbook ---------------------------------------------------------

_BRANCHES = [
    ("Harbour Street", "8am to 8pm", "a children's corner and a café"),
    ("Old Mill", "9am to 6pm", "a large second-hand section"),
    ("Station Square", "7am to 9pm", "a travel and maps section"),
    ("Riverside", "9am to 7pm", "a poetry room"),
    ("Hilltop", "10am to 6pm", "a comics and graphic novels floor"),
    ("Market Lane", "9am to 5pm", "a cookery demonstration kitchen"),
    ("University Road", "8am to 10pm", "a textbook buy-back desk"),
    ("Canal Wharf", "10am to 8pm", "a rare books cabinet"),
    ("Northgate", "9am to 6pm", "a local history shelf"),
    ("Seaview", "10am to 5pm", "a quiet reading terrace"),
]

_COUNTRIES = [
    "Australia",
    "Austria",
    "Belgium",
    "Brazil",
    "Canada",
    "Chile",
    "Denmark",
    "Egypt",
    "Finland",
    "France",
    "Germany",
    "Greece",
    "India",
    "Indonesia",
    "Ireland",
    "Italy",
    "Japan",
    "Kenya",
    "Malaysia",
    "Mexico",
    "Netherlands",
    "New Zealand",
    "Nigeria",
    "Norway",
    "Poland",
    "Portugal",
    "Singapore",
    "South Africa",
    "South Korea",
    "Spain",
    "Sri Lanka",
    "Sweden",
    "Switzerland",
    "Thailand",
    "Turkey",
    "United Kingdom",
    "United States",
    "Vietnam",
]

_GENRES = [
    "literary fiction",
    "crime",
    "science fiction",
    "fantasy",
    "romance",
    "history",
    "biography",
    "travel",
    "cookery",
    "gardening",
    "poetry",
    "children's picture books",
    "young adult",
    "graphic novels",
    "science",
    "philosophy",
    "art and design",
    "music",
]


def handbook() -> str:
    """The staff handbook: long, fixed text that is the same on every call."""
    lines = [
        f"You are the customer help assistant for {SHOP}, an independent bookshop with "
        f"{len(_BRANCHES)} branches and an online store.",
        "",
        "## How to help",
        "- Be warm, brief and precise. Answer the customer's actual question first.",
        "- Use the search_help tool for policies and lookup_order for order details. "
        "Never guess an order's status or a policy: look it up.",
        "- Give dates and numbers exactly as the tools return them.",
        "- If you cannot help, say so and offer to pass the question to a staff member.",
        "",
        "## Branches",
    ]
    for name, hours, feature in _BRANCHES:
        lines.append(
            f"- {name} branch: open {hours} Monday to Saturday and 10am to 4pm on Sunday. "
            f"It has {feature}. Click-and-collect orders are held there for 14 days."
        )
    lines += ["", "## International shipping (rates per parcel up to 2 kg)"]
    for i, country in enumerate(_COUNTRIES):
        standard = 8 + (i * 3) % 17
        express = standard + 12 + i % 5
        days = 4 + i % 9
        lines.append(
            f"- {country}: standard {standard} dollars in about {days} to {days + 4} "
            f"working days; express {express} dollars in about {max(2, days // 2)} working "
            "days. Customs fees, if any, are paid by the customer on delivery."
        )
    lines += ["", "## Staff recommendations by genre"]
    for i, genre in enumerate(_GENRES):
        lines.append(
            f"- {genre.capitalize()}: the {_BRANCHES[i % len(_BRANCHES)][0]} team runs a monthly "
            f"{genre} reading group and keeps a shelf of staff picks, refreshed on the first "
            f"Saturday of each month. Customers can ask for a personal list of {3 + i % 4} "
            "suggestions by email."
        )
    lines += ["", "## Weekly events calendar"]
    weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    for b, (name, _, _) in enumerate(_BRANCHES):
        for d, day in enumerate(weekdays):
            genre = _GENRES[(b + d) % len(_GENRES)]
            lines.append(
                f"- {name}, {day}: {genre} table at {10 + (b + d) % 8}am, "
                f"{'signing session' if (b + d) % 3 == 0 else 'open browsing'} until "
                f"{2 + (b * d) % 5}pm."
            )
    lines += [
        "",
        "## Events",
        "- Author talks are free but need a ticket from the events page.",
        "- Children's story time runs every Saturday at 10am in branches with a children's corner.",
        "- Book clubs meet monthly; members get 10 percent off the club's chosen book.",
        "",
        "## Escalation",
        "- Complaints about staff, safety or data go to a manager the same day.",
        "- Refunds over 200 dollars need a manager's approval.",
        "- Never share another customer's order details.",
    ]
    return "\n".join(lines)
