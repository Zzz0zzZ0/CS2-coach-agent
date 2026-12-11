import hashlib
import os
import json
import logging
import traceback
import numpy as np
import pandas as pd

from demoparser2 import DemoParser

from app.services.round_windows import PARSER_VERSION, match_windows, partition_events

logger = logging.getLogger(__name__)

class TacticalDemoParser:
    """
    全能且高阶的战术复盘 Demo 解析器。
    严格剔除了无意义的每秒全图移动帧追踪，专注于关键击杀链、投掷物落地和战术流转事件。
    """
    def __init__(self, demo_path: str):
        self.demo_path = demo_path
        self.parser = None
        
        if not os.path.exists(demo_path):
            logger.warning(f"Demo 文件尚未放置: {demo_path}")
        else:
            try:
                self.parser = DemoParser(demo_path)
            except Exception as e:
                logger.error(f"加载 Demo 库失败: {e}")

    def _safe_convert(self, val):
        """处理 NumPy 数据类型的 JSON 序列化兼容问题"""
        if isinstance(val, (np.bool_, bool)):
            return bool(val)
        if isinstance(val, (np.integer, int)):
            return int(val)
        if isinstance(val, (np.floating, float)):
            return float(val) if not np.isnan(val) else None
        return str(val) if val is not None else None

    def _parse_event(self, event_name: str, *, player=None, other=None) -> pd.DataFrame:
        """Read one event with demoparser2's current API.

        demoparser2 returns an empty list for events that do not occur in a
        demo, while populated events are returned as DataFrames. Normalizing
        both cases here keeps the rest of the pipeline format-independent.
        """
        if not self.parser:
            return pd.DataFrame()
        try:
            frame = self.parser.parse_event(event_name, player=player, other=other)
        except Exception as error:
            logger.warning("Unable to parse demo event %s: %s", event_name, error)
            return pd.DataFrame()
        return frame if isinstance(frame, pd.DataFrame) else pd.DataFrame()

    def _parse_ticks(self, wanted_props, ticks) -> pd.DataFrame:
        if not self.parser:
            return pd.DataFrame()
        try:
            frame = self.parser.parse_ticks(wanted_props, ticks=ticks)
        except Exception as error:
            logger.warning("Unable to parse requested demo ticks: %s", error)
            return pd.DataFrame()
        return frame if isinstance(frame, pd.DataFrame) else pd.DataFrame()

    def parse_opening_snapshots(self, *, max_rounds: int | None = None) -> dict:
        """Extract both sides at five opening offsets without changing event parsing."""
        from app.services.opening_snapshot_service import build_opening_snapshots

        if max_rounds is not None and (isinstance(max_rounds, bool) or max_rounds < 1):
            raise ValueError("max_rounds must be a positive integer")
        if not self.parser:
            raise ValueError("A loaded demo is required for opening snapshots")
        ends, boundary = self._completed_rounds()
        if ends.empty or "tick" not in ends:
            raise ValueError("No completed match rounds found")
        if max_rounds is not None:
            ends = ends.head(max_rounds)
        freezes = self._parse_event("round_freeze_end")
        rosters = self.parse_round_rosters(ends, freezes, start_tick=boundary)
        windows = []
        previous = boundary
        seconds = (10, 12, 15, 18, 20)
        for number, end_tick in enumerate(ends["tick"], 1):
            freeze_tick = rosters.get(number, {}).get("roster_tick")
            windows.append({
                "round_number": number, "start_tick": int(previous),
                "freeze_end_tick": freeze_tick, "end_tick": int(end_tick),
                **rosters.get(number, {}),
            })
            previous = end_tick
        ticks = sorted({
            item["freeze_end_tick"] + second * 64
            for item in windows if item["freeze_end_tick"] is not None
            and item["freeze_end_tick"] + 20 * 64 <= item["end_tick"]
            for second in seconds
        })
        frame = self._parse_ticks([
            "X", "Y", "Z", "health", "current_equip_value",
            "team_name", "team_clan_name", "last_place_name",
        ], ticks) if ticks else pd.DataFrame()
        return {
            "schema_version": "opening-v0.1",
            "map_name": self.parser.parse_header().get("map_name", "Unknown"),
            "tick_rate": 64, "tick_rate_status": "assumed_not_measured",
            "time_alignment": "tick_offsets_not_pause_corrected",
            "snapshot_seconds": list(seconds),
            "rounds": build_opening_snapshots(windows, frame, seconds),
        }

    @staticmethod
    def _number(value, default=0.0) -> float:
        try:
            result = float(value)
            return default if np.isnan(result) else result
        except (TypeError, ValueError):
            return default

    def _flash_blind_frame(self, native_blinds: pd.DataFrame, flashes: pd.DataFrame) -> pd.DataFrame:
        """Normalize native blind events or recover them from flash-duration deltas."""
        flashes_by_tick = {}
        if not flashes.empty and "tick" in flashes.columns:
            for tick, rows in flashes.groupby("tick"):
                flashes_by_tick[int(tick)] = [row for _, row in rows.iterrows()]

        records = []
        if not native_blinds.empty and "tick" in native_blinds.columns:
            for _, blind in native_blinds.iterrows():
                candidates = flashes_by_tick.get(int(blind.get("tick", 0)), [])
                flash = candidates[0] if len(candidates) == 1 else None
                records.append(self._flash_record(blind, flash, "player_blind"))
            return pd.DataFrame(records)

        if flashes.empty or "tick" not in flashes.columns:
            return pd.DataFrame()
        flash_ticks = sorted({int(tick) for tick in flashes["tick"]})
        wanted_ticks = sorted({tick + offset for tick in flash_ticks for offset in (-1, 0) if tick + offset >= 0})
        tick_frame = self._parse_ticks(
            [
                "flash_duration", "health", "team_name", "team_clan_name",
                "last_place_name", "X", "Y", "Z",
            ],
            wanted_ticks,
        )
        required = {"tick", "steamid", "name", "flash_duration"}
        if tick_frame.empty or not required.issubset(tick_frame.columns):
            return pd.DataFrame()
        rows = {
            (int(row.get("tick", 0)), str(row.get("steamid", ""))): row
            for _, row in tick_frame.iterrows()
        }
        for tick in flash_ticks:
            candidates = flashes_by_tick.get(tick, [])
            flash = candidates[0] if len(candidates) == 1 else None
            for (row_tick, steamid), current in rows.items():
                if row_tick != tick:
                    continue
                previous = rows.get((tick - 1, steamid))
                current_duration = self._number(current.get("flash_duration"))
                previous_duration = self._number(previous.get("flash_duration")) if previous is not None else 0.0
                if current_duration <= 0 or np.isclose(current_duration, previous_duration):
                    continue
                if "health" in current and self._number(current.get("health")) <= 0:
                    continue
                record = self._flash_record(
                    current,
                    flash,
                    "flash_duration_delta",
                    duration=current_duration,
                )
                if len(candidates) > 1:
                    candidate_records = [{
                        "name": str(candidate.get("user_name", "Unknown")),
                        "steamid": self._safe_convert(candidate.get("user_steamid")),
                        "team": self._safe_convert(candidate.get("user_team_clan_name")),
                        "side": self._safe_convert(candidate.get("user_team_name")),
                        "area": self._safe_convert(candidate.get("user_last_place_name")),
                        "flash_xyz": [
                            self._safe_convert(candidate.get("x")),
                            self._safe_convert(candidate.get("y")),
                            self._safe_convert(candidate.get("z")),
                        ],
                    } for candidate in candidates]
                    teams = {item["team"] for item in candidate_records if item["team"]}
                    sides = {item["side"] for item in candidate_records if item["side"]}
                    record.update({
                        "attacker": " / ".join(item["name"] for item in candidate_records),
                        "attacker_team": next(iter(teams)) if len(teams) == 1 else None,
                        "attacker_side": next(iter(sides)) if len(sides) == 1 else None,
                        "attribution": "simultaneous_flash_candidates",
                        "attacker_candidates": candidate_records,
                    })
                records.append(record)
        logger.info(
            "Recovered %s flash-blind events from %s flash detonations",
            len(records),
            len(flash_ticks),
        )
        return pd.DataFrame(records)

    def _flash_record(self, victim, flash, source: str, duration=None) -> dict:
        if flash is not None:
            attacker_name = flash.get("user_name", "Unknown")
            attacker_steamid = flash.get("user_steamid")
            attacker_team = flash.get("user_team_clan_name")
            attacker_side = flash.get("user_team_name")
            attacker_area = flash.get("user_last_place_name")
            flash_xyz = [flash.get("x"), flash.get("y"), flash.get("z")]
        else:
            attacker_name = victim.get("attacker_name", "Unknown")
            attacker_steamid = victim.get("attacker_steamid")
            attacker_team = victim.get("attacker_team_clan_name")
            attacker_side = victim.get("attacker_team_name")
            attacker_area = victim.get("attacker_last_place_name")
            flash_xyz = [None, None, None]
        return {
            "tick": self._safe_convert(victim.get("tick")),
            "victim": str(victim.get("user_name", victim.get("name", "Unknown"))),
            "victim_steamid": self._safe_convert(victim.get("user_steamid", victim.get("steamid"))),
            "victim_team": self._safe_convert(victim.get("user_team_clan_name", victim.get("team_clan_name"))),
            "victim_side": self._safe_convert(victim.get("user_team_name", victim.get("team_name"))),
            "victim_area": self._safe_convert(victim.get("user_last_place_name", victim.get("last_place_name"))),
            "attacker": str(attacker_name),
            "attacker_steamid": self._safe_convert(attacker_steamid),
            "attacker_team": self._safe_convert(attacker_team),
            "attacker_side": self._safe_convert(attacker_side),
            "attacker_area": self._safe_convert(attacker_area),
            "blind_duration": self._safe_convert(
                duration if duration is not None else victim.get("blind_duration", 0.0)
            ),
            "victim_xyz": [
                self._safe_convert(victim.get("user_X", victim.get("X"))),
                self._safe_convert(victim.get("user_Y", victim.get("Y"))),
                self._safe_convert(victim.get("user_Z", victim.get("Z"))),
            ],
            "flash_xyz": [self._safe_convert(value) for value in flash_xyz],
            "source": source,
        }

    @staticmethod
    def _is_combat_kill(kill) -> bool:
        attacker = str(kill.get("attacker_name") or "")
        victim = str(kill.get("user_name") or "")
        weapon = str(kill.get("weapon") or "").lower()
        attacker_team = str(kill.get("attacker_team_clan_name") or "")
        victim_team = str(kill.get("user_team_clan_name") or "")
        return bool(
            attacker and victim and attacker != victim and weapon != "world"
            and not (attacker_team and victim_team and attacker_team == victim_team)
        )

    def _completed_rounds(self):
        """Keep the last announced match session, excluding pre-restart rounds."""
        ends = self._parse_event("round_end")
        if "round" in ends:
            ends = ends[ends["round"] > 0]
        interruptions = []
        if "winner" in ends:
            if "tick" in ends:
                interruptions = ends.loc[ends["winner"].isna(), "tick"].dropna().astype(int).tolist()
            ends = ends[ends["winner"].notna()]
        boundary = 0
        starts = pd.DataFrame()
        if not ends.empty and "tick" in ends:
            announcements = self._parse_event("round_announce_match_start")
            starts = self._parse_event("round_start")
            if "tick" in announcements and "tick" in starts:
                announced = announcements.loc[announcements["tick"] <= ends["tick"].max(), "tick"]
                if not announced.empty:
                    candidates = starts.loc[starts["tick"] <= announced.max(), "tick"]
                    if not candidates.empty:
                        boundary = int(candidates.max())
                        ends = ends[ends["tick"] > boundary]
            ends = ends.sort_values("tick")
        ends = ends.reset_index(drop=True)
        ends.attrs["starts"] = starts["tick"].dropna().astype(int).tolist() if "tick" in starts else []
        ends.attrs["interruptions"] = interruptions
        return ends, boundary

    def parse_round_rosters(self, round_ends=None, freeze_ends=None, start_tick=0) -> dict:
        """Capture the active roster at freeze end; incomplete snapshots stay explicit."""
        if round_ends is None:
            ends, start_tick = self._completed_rounds()
        else:
            ends = round_ends.copy()
        freezes = self._parse_event("round_freeze_end") if freeze_ends is None else freeze_ends
        if "round" in ends:
            ends = ends[ends["round"] > 0]
        if "winner" in ends:
            ends = ends[ends["winner"].notna()]
        if ends.empty or "tick" not in ends:
            return {}
        windows = match_windows(
            ends["tick"].astype(int).tolist(), ends.attrs.get("starts", []),
            freezes["tick"].dropna().astype(int).tolist() if "tick" in freezes else [],
            ends.attrs.get("interruptions", []), start_tick,
        )
        round_ticks = {number: w["freeze_end_tick"] for number, w in windows.items()}
        ticks = sorted({tick for tick in round_ticks.values() if tick is not None})
        frame = self._parse_ticks(["team_name", "team_clan_name"], ticks) if ticks else pd.DataFrame()
        result = {}
        for number, tick in round_ticks.items():
            participants = {}
            rows = frame[frame["tick"] == tick] if "tick" in frame and tick is not None else pd.DataFrame()
            for _, row in rows.iterrows():
                side = {"TERRORIST": "T", "T": "T", "CT": "CT", "COUNTERTERRORIST": "CT"}.get(str(row.get("team_name", "")).upper())
                steamid = self._safe_convert(row.get("steamid"))
                if side and steamid and str(steamid) not in {"0", "nan"}:
                    participants[str(steamid)] = {
                        "steamid": str(steamid), "name": self._safe_convert(row.get("name")),
                        "team": self._safe_convert(row.get("team_clan_name")), "side": side,
                    }
            roster = list(participants.values())
            complete = len(roster) == 10 and all(sum(p["side"] == side for p in roster) == 5 for side in ("T", "CT"))
            result[number] = {**windows[number], "participants": roster, "participants_complete": complete, "roster_tick": tick}
        return result

    def parse_to_dict(self) -> dict:
        if not self.parser:
            logger.error("解析引擎空转，因为并未成功持有一个真实的 .dem 文件句柄。")
            return {}

        logger.info(f"🚀 核心解析引擎已挂载！开始切入 Demo: {self.demo_path}")
        
        try:
            df_rounds_end, match_start_tick = self._completed_rounds()
            if df_rounds_end.empty:
                logger.warning("并未捕获到有效回合数据，文件可能已损坏。")
                return {}

            player_fields = ["X", "Y", "Z", "team_name", "team_clan_name", "last_place_name"]
            df_kills = self._parse_event("player_death", player=player_fields)
            df_bomb = self._parse_event("bomb_planted", player=player_fields)
            df_freeze_end = self._parse_event("round_freeze_end")
            
            df_smokes = self._parse_event("smokegrenade_detonate", player=player_fields)
            df_flashes = self._parse_event("flashbang_detonate", player=player_fields)
            df_blind = self._flash_blind_frame(
                self._parse_event("player_blind", player=player_fields),
                df_flashes,
            )
            df_inferno = self._parse_event("inferno_startburn", player=player_fields)
            if df_inferno.empty:
                df_inferno = self._parse_event("inferno_startfire", player=player_fields)
            df_he = self._parse_event("hegrenade_detonate", player=player_fields)

            try:
                map_name = self.parser.parse_header().get('map_name', 'Unknown')
            except:
                map_name = "Unknown"
                
            digest = getattr(self, "demo_sha256", None)
            if not digest and os.path.isfile(self.demo_path):
                with open(self.demo_path, "rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
            match_data = {
                "demo_sha256": digest,
                "match_id": os.path.basename(self.demo_path).split('.')[0],
                "map_name": map_name,
                "match_start_tick": match_start_tick,
                "parser_version": PARSER_VERSION,
                "rounds": []
            }

            logger.info(f"=== 地图识别完毕: [{map_name}], 共探测到 {len(df_rounds_end)} 个有效回合 ===")

            rosters = self.parse_round_rosters(df_rounds_end, df_freeze_end, start_tick=match_start_tick)
            round_idx = 1
            for position, (_, round_row) in enumerate(df_rounds_end.iterrows()):
                current_tick = round_row.get("tick", 0)
                prev_tick = df_rounds_end.iloc[position - 1]["tick"] if position > 0 else match_start_tick
                
                round_detail = {
                    "round_number": round_idx,
                    "previous_end_tick": self._safe_convert(prev_tick) if position else None,
                    "end_tick": self._safe_convert(current_tick),
                    "winner": str(round_row.get("winner", "Unknown")),
                    "reason": str(round_row.get("reason", "Unknown")),
                    "kills": [],
                    "grenades": [],
                    "flash_blinds": [],
                    "plants": []
                }

                round_detail.update(rosters[round_idx])
                # Gather the entire inter-end interval first so excluded events
                # remain auditable. Only the live partition reaches metrics.
                if not df_kills.empty and 'tick' in df_kills.columns:
                    kills_in_round = df_kills[(df_kills['tick'] > prev_tick) & (df_kills['tick'] <= current_tick)]
                    combat_kills = [kill for _, kill in kills_in_round.iterrows() if self._is_combat_kill(kill)]
                    if combat_kills:
                        for kill in combat_kills:
                            round_detail["kills"].append({
                                "tick": self._safe_convert(kill.get("tick")),
                                "killer": str(kill.get("attacker_name", "Environment")),
                                "killer_steamid": self._safe_convert(kill.get("attacker_steamid")),
                                "killer_team": self._safe_convert(kill.get("attacker_team_clan_name")),
                                "killer_side": self._safe_convert(kill.get("attacker_team_name")),
                                "killer_area": self._safe_convert(kill.get("attacker_last_place_name")),
                                "victim": str(kill.get("user_name", "Unknown")),
                                "victim_steamid": self._safe_convert(kill.get("user_steamid")),
                                "victim_team": self._safe_convert(kill.get("user_team_clan_name")),
                                "victim_side": self._safe_convert(kill.get("user_team_name")),
                                "victim_area": self._safe_convert(kill.get("user_last_place_name")),
                                "assister": str(kill.get("assister_name", "Unknown")),
                                "assister_steamid": self._safe_convert(kill.get("assister_steamid")),
                                "assister_team": self._safe_convert(kill.get("assister_team_clan_name")),
                                "assister_side": self._safe_convert(kill.get("assister_team_name")),
                                "assisted_flash": self._safe_convert(kill.get("assistedflash", False)),
                                "distance": self._safe_convert(kill.get("distance")),
                                "through_smoke": self._safe_convert(kill.get("thrusmoke", False)),
                                "attacker_blind": self._safe_convert(kill.get("attackerblind", False)),
                                "weapon": str(kill.get("weapon", "Unknown")),
                                "is_headshot": self._safe_convert(kill.get("headshot")),
                                "location": {
                                    "victim_xyz": [self._safe_convert(kill.get("user_X")), self._safe_convert(kill.get("user_Y")), self._safe_convert(kill.get("user_Z"))],
                                    "killer_xyz": [self._safe_convert(kill.get("attacker_X")), self._safe_convert(kill.get("attacker_Y")), self._safe_convert(kill.get("attacker_Z"))]
                                }
                            })

                for nade_type, df_nade in [
                    ("Smoke", df_smokes),
                    ("Flash", df_flashes),
                    ("Molotov/Incendiary", df_inferno),
                    ("HE", df_he),
                ]:
                    if not df_nade.empty and 'tick' in df_nade.columns:
                        nades_in_round = df_nade[(df_nade['tick'] > prev_tick) & (df_nade['tick'] <= current_tick)]
                        for _, nade in nades_in_round.iterrows():
                            round_detail["grenades"].append({
                                "tick": self._safe_convert(nade.get("tick")),
                                "type": nade_type,
                                "thrower": str(nade.get("user_name", "Unknown")),
                                "thrower_steamid": self._safe_convert(nade.get("user_steamid")),
                                "thrower_team": self._safe_convert(nade.get("user_team_clan_name")),
                                "thrower_side": self._safe_convert(nade.get("user_team_name")),
                                "thrower_area": self._safe_convert(nade.get("user_last_place_name")),
                                "thrower_xyz": [self._safe_convert(nade.get("user_X")), self._safe_convert(nade.get("user_Y")), self._safe_convert(nade.get("user_Z"))],
                                "detonation_xyz": [self._safe_convert(nade.get("x", nade.get("user_X"))), self._safe_convert(nade.get("y", nade.get("user_Y"))), self._safe_convert(nade.get("z", nade.get("user_Z")))]
                            })

                if not df_blind.empty and 'tick' in df_blind.columns:
                    blinds_in_round = df_blind[(df_blind['tick'] > prev_tick) & (df_blind['tick'] <= current_tick)]
                    for _, blind in blinds_in_round.iterrows():
                        flash_blind = {
                            "tick": self._safe_convert(blind.get("tick")),
                            "victim": str(blind.get("victim", "Unknown")),
                            "victim_steamid": self._safe_convert(blind.get("victim_steamid")),
                            "victim_team": self._safe_convert(blind.get("victim_team")),
                            "victim_side": self._safe_convert(blind.get("victim_side")),
                            "victim_area": self._safe_convert(blind.get("victim_area")),
                            "attacker": str(blind.get("attacker", "Unknown")),
                            "attacker_steamid": self._safe_convert(blind.get("attacker_steamid")),
                            "attacker_team": self._safe_convert(blind.get("attacker_team")),
                            "attacker_side": self._safe_convert(blind.get("attacker_side")),
                            "attacker_area": self._safe_convert(blind.get("attacker_area")),
                            "blind_duration": self._safe_convert(blind.get("blind_duration", 0.0)),
                            "victim_xyz": blind.get("victim_xyz", [None, None, None]),
                            "flash_xyz": blind.get("flash_xyz", [None, None, None]),
                            "source": str(blind.get("source", "player_blind")),
                        }
                        if pd.notna(blind.get("attribution")) and blind.get("attribution"):
                            flash_blind["attribution"] = str(blind.get("attribution"))
                            flash_blind["attacker_candidates"] = blind.get("attacker_candidates", [])
                        round_detail["flash_blinds"].append(flash_blind)

                if not df_bomb.empty and 'tick' in df_bomb.columns:
                    plants_in_round = df_bomb[(df_bomb['tick'] > prev_tick) & (df_bomb['tick'] <= current_tick)]
                    for _, plant in plants_in_round.iterrows():
                        round_detail["plants"].append({
                            "tick": self._safe_convert(plant.get("tick")),
                            "planter": str(plant.get("user_name", "Unknown")),
                            "planter_steamid": self._safe_convert(plant.get("user_steamid")),
                            "planter_team": self._safe_convert(plant.get("user_team_clan_name")),
                            "planter_side": self._safe_convert(plant.get("user_team_name")),
                            "planter_area": self._safe_convert(plant.get("user_last_place_name")),
                            "position": [self._safe_convert(plant.get("user_X")), self._safe_convert(plant.get("user_Y")), self._safe_convert(plant.get("user_Z"))],
                            "site": str(plant.get("user_last_place_name") or plant.get("site", "Unknown")),
                            "site_entity_id": self._safe_convert(plant.get("site")),
                        })

                partition_events(round_detail)
                match_data["rounds"].append(round_detail)
                logger.info(f"✅ 第 {round_idx} 回合战术切片组装完毕 | 记录了 {len(round_detail['kills'])} 次击杀 & {len(round_detail['grenades'])} 次道具施放。")
                round_idx += 1

            return match_data

        except Exception as e:
            logger.error(f"解析过程中发生致命错误: {str(e)}")
            logger.error(traceback.format_exc())
            return {}
