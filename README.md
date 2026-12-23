# Autonomous Hotel Front Desk

A Python program that runs the front desk of a small hotel (20 rooms, 4 floors) through the hotel's API. It gives guests rooms, sends cleaners and repairs, answers messages, and reacts to surprise notices such as a closed floor.

## The business problem

In a small hotel, one person often does check-in, housekeeping, repairs and guest messages at the same time. Rooms are not ready, messages are missed and urgent problems wait. This program does the routine work all day and leaves the important decisions to people: refund requests and safety problems always go to a manager, and it never promises money.

## What it does

- **Rooms:** matches waiting, moving and upcoming guests to rooms together, so one guest does not take the only room that suits another. Room size and step-free access are strict rules. Comments such as "quiet room" or "high floor" are preferences.
- **Cleaning:** cleans the rooms that are needed soonest first, and never sends a cleaner into an occupied room.
- **Messages:** finds the topics, replies, sends the repair person when something is broken, and escalates refunds and danger.
- **Notices:** turns a plain-English notice into a plan (rooms to close, guests to move, deadline, staff changes) and prints it, so a person can check or correct it.

## Tech stack, and why

| Choice | Reason |
|---|---|
| Python, standard library only | Nothing to install, runs on any computer |
| Polling loop with retries | The hotel system is old and often answers 503 or 504 |
| Hungarian algorithm | Finds the best overall room plan, not just the best room for one guest |
| Claude API (optional) | Understands free text better than keywords. Calls run in the background so they never stop the hotel |
| Keyword rules | Used when there is no AI key or the AI call fails |
| Typed commands | A person can correct the program while it runs |

## How to run

Python 3.8 or newer.

Windows PowerShell:

```
$env:HOTEL_API_KEY="your hotel key"
$env:ANTHROPIC_API_KEY="your Claude API key"
python hotel.py
```

Mac or Linux: use `export NAME="value"` and `python3 hotel.py`.

`ANTHROPIC_API_KEY` is optional. Start a hotel day, and the program begins by itself. If it stops during a day, run the same command again.

Useful commands while it runs: `state`, `block 401 402`, `unblock 401`, `cleaners 1`, `fix 203`, `assign B12 104`. The full list is at the top of `hotel.py`.

## Result of the final run

**64 / 100**, with AI switched off (keyword rules only).

| Part | Score |
|---|---|
| The notice | 25 / 25 |
| Cleaning | 9.2 / 10 |
| Messages and repairs | 13.3 / 20 |
| Rooms for guests | 13 / 30 |
| Guest requests | 3.8 / 15 |

The program was changed and restarted several times during the run, and some actions were typed by hand. The notice ("nobody can stay above floor 3") was not understood by the keyword rules, so floor 4 was closed with the `block` command.

## What went wrong, and what changed afterwards

The code in this repository is newer than the code used in the final run.

- **Missing bookings.** The booking report has several pages and the program read only the first, so it did not know what some guests needed. Three guests left without a room. It now reads every page.
- **Old data.** The program kept the practice day's data when the final run started, and moved a guest for no reason. It now notices a new day and starts clean.
- **Rejected rooms.** It offered the same unsuitable room again and again. It now tries a different room.
- **Times** such as `5:30pm` are now read correctly.

## Known limits

- Without an AI key, unusual wording and other languages are often misunderstood.
- Rooms closed by a notice are not cleaned until they are opened again.

## How it was built

Built with help from an AI assistant for writing, testing and debugging the code.
