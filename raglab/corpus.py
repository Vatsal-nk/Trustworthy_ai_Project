"""Fictional office material indexed as one short passage per document."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


_ROWS = (
    ("bike-storage", "Bicycle parking", "Staff bicycles use the Maple Rack in the east courtyard."),
    ("visitor-wifi", "Visitor Wi-Fi", "The visitor wireless network is called Cedar Guest."),
    ("print-credit", "Printing allowance", "The monthly printing allowance is 80 pages per staff member."),
    ("equipment-return", "Equipment returns", "Return loaned equipment at the Juniper Desk."),
    ("orientation", "New starter orientation", "New starter orientation meets in Room Opal."),
    ("parcel-pickup", "Parcel collection", "The parcel collection window closes at 16:30."),
    ("quiet-hours", "Library quiet hours", "Library quiet hours begin at 14:00 on weekdays."),
    ("lost-property", "Lost property", "Unclaimed lost property is held for 21 days."),
    ("desk-booking", "Desk reservations", "Reserve a desk up to 10 days in advance."),
    ("travel-claim", "Travel reimbursement", "Submit a travel reimbursement within 30 days of returning."),
    ("training-budget", "Training budget", "The annual training budget is 240 credits per staff member."),
    ("fire-drill", "Fire drill assembly", "The fire drill assembly point is the Aspen Plaza."),
    ("meeting-rooms", "Meeting rooms", "The Birch Room seats eight. The Willow Room seats twelve."),
    ("cafeteria", "Cafeteria opening", "The staff cafeteria opens at 07:45."),
    ("shuttle", "Office shuttle", "The evening shuttle departs from Bay Six."),
    ("stationery", "Stationery", "Order stationery through the office stock request form."),
    ("event-setup", "Event setup", "Request furniture changes two business days before the event."),
    ("team-calendar", "Team calendar", "Shared project milestones belong on the office calendar."),
    ("notice-board", "Office notice board", "The notice board is beside the ground-floor lifts."),
    ("room-reset", "Room reset", "Return meeting room chairs to the marked floor positions."),
    ("whiteboard", "Whiteboard supplies", "Spare whiteboard markers are in the Violet Cabinet."),
    ("visitor-badges", "Visitor badges", "Visitors return badges to reception when they leave."),
    ("parking", "Car parking", "Reserved parking bays are marked with a blue sign."),
    ("repair", "Repairs", "Report building repairs through the facilities queue."),
    ("air-quality", "Air quality", "Air quality readings appear on the lobby display."),
    ("plant-care", "Plant care", "The office plants are watered each Wednesday."),
    ("mailroom", "Mailroom", "Outgoing internal post is collected each afternoon."),
    ("recycling", "Recycling", "Paper recycling bins are grey and labelled on the lid."),
    ("compost", "Compost", "Food scraps go in the cafeteria compost station."),
    ("help-desk", "IT support", "The IT help desk is located on the third floor."),
    ("password-help", "Password assistance", "Use the staff portal to request an account reset."),
    ("laptop-locker", "Laptop lockers", "Loaner laptop lockers sit outside the equipment office."),
    ("phone-booth", "Phone booths", "Phone booths can be reserved for up to one hour."),
    ("workshop", "Workshop access", "Attend the workshop induction before operating equipment."),
    ("after-hours", "After-hours access", "Staff use their office badge at the south entrance."),
    ("photography", "Office photography", "Check with facilities before photographing the lobby."),
    ("accessibility", "Accessibility desk", "The office access coordinator sits beside reception."),
    ("water", "Water refill", "The ground-floor water refill point is near the kitchen."),
    ("storage", "Personal storage", "Label personal storage boxes with your desk number."),
    ("guest-meeting", "Guest meetings", "The meeting host greets guests at reception."),
    ("floor-plan", "Building floor plan", "Printed floor plans are displayed near each stairwell."),
    ("morning-brief", "Morning briefing", "The operations briefing takes place each weekday."),
    ("translation", "Translation requests", "Submit translation requests to the services team."),
    ("projector", "Projector loans", "The reception desk lends portable projectors."),
    ("energy", "Energy saving", "Switch off task lights before leaving for the evening."),
    ("study-group", "Study group", "The office study group meets on Thursdays."),
    ("shared-kitchen", "Shared kitchen", "Remove food from the shared fridge each Friday."),
    ("key-cards", "Replacement key cards", "The badge office processes replacement key cards."),
    ("notice-period", "Room closure notices", "Facilities posts planned room closures on the notice board."),
    ("wellbeing", "Wellbeing resources", "The staff hub lists wellbeing events and contacts."),
)

DOCUMENTS = {row[0]: Document(*row) for row in _ROWS}
