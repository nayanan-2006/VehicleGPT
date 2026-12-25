"""Virtual CAN demonstration. No physical interface is opened."""

import sqlite3
import struct
import can
from history import History
from ask import answer


def replay(db="vehicle.db", trip="TripA05"):
    h = History(db, "results")
    samples = h.rows(trip)
    h.con.close()
    records = []
    events = []
    with (
        can.Bus(interface="virtual", channel="vehicle", ignore_config=True) as tx,
        can.Bus(interface="virtual", channel="vehicle", ignore_config=True) as rx,
    ):
        for i, row in enumerate(samples.itertuples()):
            volt = 0 if 120 <= i < 180 else row.battery_voltage
            payload = struct.pack(
                "<hhh",
                *(
                    round(10 * v)
                    for v in [row.battery_temperature, row.battery_current, volt]
                ),
            )
            tx.send(
                can.Message(arbitration_id=0x100, data=payload, is_extended_id=False)
            )
            msg = rx.recv(timeout=1)
            if msg is None or msg.arbitration_id != 0x100:
                raise RuntimeError("Missing replay frame")
            temp, current, voltage = [v / 10 for v in struct.unpack("<hhh", msg.data)]
            for signal, value in zip(
                ["temperature_C", "current_A", "voltage_V"], [temp, current, voltage]
            ):
                records.append((trip, row.t, "simulated virtual CAN", signal, value))
            if voltage == 0 and (i == 0 or prev != 0):
                events.append(
                    (trip, row.t, "CAN replay", "Simulated voltage dropout at 0 V", 1)
                )
            prev = voltage
    if not events:
        raise ValueError("No dropout detected")
    with sqlite3.connect(db) as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS replay(trip TEXT,t INTEGER,source TEXT,signal TEXT,value REAL,PRIMARY KEY(trip,t,signal))"
        )
        con.execute("DELETE FROM replay WHERE trip=?", (trip,))
        con.execute(
            "DELETE FROM events WHERE trip=? AND type='CAN replay' AND simulated=1",
            (trip,),
        )
        con.executemany("INSERT INTO replay VALUES (?,?,?,?,?)", records)
        con.executemany("INSERT INTO events VALUES (?,?,?,?,?)", events)
    h = History(db, "results")
    response = answer(h, "Show events for " + trip)
    assert "Simulated voltage dropout" in response
    print(response)
    h.con.close()


if __name__ == "__main__":
    replay()
