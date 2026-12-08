// Aliases over the types generated from FastAPI's OpenAPI schema (npm run gen:api).
import type { components } from "./schema";

type S = components["schemas"];
export type TokenOut = S["TokenOut"];
export type UserOut = S["UserOut"];
export type CaseOut = S["CaseOut"];
export type AtmOut = S["AtmOut"];
export type AtmIn = S["AtmIn"];
export type JobOut = S["JobOut"];
export type ClipOut = S["ClipOut"];
export type TxnOut = S["TxnOut"];
export type TxnIn = S["TxnIn"];
export type CandidateOut = S["CandidateOut"];
export type TrackOut = S["TrackOut"];
export type TrackSamplesOut = S["TrackSamplesOut"];
export type FaceOut = S["FaceOut"];
export type EnhancementOut = S["EnhancementOut"];
export type SearchOut = S["SearchOut"];
export type HitOut = S["HitOut"];
export type BehaviourOut = S["BehaviourOut"];
export type ExportOut = S["ExportOut"];
export type AuditOut = S["AuditOut"];
export type VerifyOut = S["VerifyOut"];
export type KeyframeOut = S["KeyframeOut"];
export type PersonOut = S["PersonOut"];
export type AppearanceSearchIn = S["AppearanceSearchIn"];
export type AppearanceHitOut = S["AppearanceHitOut"];
export type AppearanceSearchOut = S["AppearanceSearchOut"];
export type EpisodeOut = S["EpisodeOut"];
export type EpisodeReviewIn = S["EpisodeReviewIn"];

export interface PersonAttrs {
  upper_type?: string | null;
  upper_color?: string | null;
  upper_secondary_color?: string | null;
  upper_pattern?: string | null;
  sleeve_length?: string | null;
  outer_type?: string | null;
  outer_color?: string | null;
  lower_type?: string | null;
  lower_color?: string | null;
  footwear_type?: string | null;
  footwear_color?: string | null;
  accessories?: string[];
  carried_objects?: string[];
  indian_attire?: string[];
  face_concealment?: string | null;
  gender?: string | null;
  age_group?: string | null;
  identifying_details?: string | null;
  visible_text?: string | null;
  summary?: string | null;
}

export type Role = "viewer" | "investigator" | "admin";
export type Language = "en" | "hi" | "raj";

export type UserWithLang = UserOut;

export interface PasswordResetRequestOut {
  id: number;
  user_id: number;
  username: string;
  user_role: Role;
  reason: string;
  status: "pending" | "approved" | "rejected";
  admin_note: string | null;
  reviewed_by: number | null;
  reviewed_by_username: string | null;
  created_at: string;
  reviewed_at: string | null;
}

export interface Timeline {
  duration: number | null;
  width?: number;
  height?: number;
  tracks: { track_id: number; track_no: number; source: string; t_start: number; t_end: number; near: [number, number][] }[];
}

export type FaceBrief = S["FaceBriefOut"];

export interface VideoFaceMatchFaceOut {
  face_id: number;
  score: number | null;
  pts: number;
  wall_time: string | null;
  total: number;
  grade: string;
  flags: string[];
  crop_url: string;
  aligned_url: string;
  frame_url: string | null;
}

export interface VideoFaceMatchTrackOut {
  track_id: number;
  track_no: number;
  clip_id: string;
  clip_name: string;
  case_id: string;
  case_ref: string;
  case_title: string;
  score: number;
  band: string;
  template_sim: number | null;
  top3_mean: number | null;
  faces: VideoFaceMatchFaceOut[];
}

export interface VideoQueryFaceOut {
  key: string;
  pts: number;
  total: number;
  grade: string;
  searchable: boolean;
  flags: string[];
  crop_url: string;
  aligned_url: string;
}

export interface VideoQueryTrackOut {
  track_no: number;
  source: string;
  t_start: number;
  t_end: number;
  faces_scored: number;
  searchable_count: number;
  skipped_reason: string | null;
  best_faces: VideoQueryFaceOut[];
  matches: VideoFaceMatchTrackOut[];
}

export interface VideoFaceSearchOut {
  id: string;
  orig_name: string;
  size: number;
  case_id: string | null;
  status: string;
  job_id: number | null;
  progress: number;
  message: string;
  error: string | null;
  created_at: string;
  finished_at: string | null;
  bands: Record<string, number>;
  calibrated: boolean;
  index_faces: number;
  index_templates: number;
  elapsed_s: number | null;
  tracks: VideoQueryTrackOut[];
}
