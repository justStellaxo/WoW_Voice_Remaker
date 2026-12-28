# Acoustic review

Studio can estimate background noise, reverb and voice consistency on WAV
masters. The estimates tell a reviewer where to listen first. **No limit has
been calibrated on real speech.** The results never change a QC status, an
approval or an export, and human ratings stay decisive.

## Run it

```bash
wow-voice-remaker qc acoustics --project ./my-pack --out acoustics.json
```

Use `--profile ID` for one voice and `--json` for the full report on standard
output. The command reads the current unrejected masters of finished jobs. It
does not write to the project. Consistency describes a set of clips, so run
it again after rendering or rejecting one. Masters that are missing, changed
or not PCM WAV appear under `unreadable`.

`eval run` adds the same measures to `unblinding_key.json` and
`bakeoff_report.json`. The blind listening packet does not contain them.

## Measures

| Field | Meaning | Limits |
| --- | --- | --- |
| `pitch_median_hz`, `pitch_iqr_semitones` | Typical pitch and its middle 50% range in voiced speech between 60 and 500 Hz | Whispering has no pitch. Creaky voices can read an octave off. |
| `noise_floor_dbfs`, `snr_estimate_db` | Level of the pauses, and speech level above it | Needs a pause of 100 ms. Breaths and music count as noise. Below about 5 dB there is no result. Values above 60 dB only mean near-silent pauses and count as 60 dB in comparisons. |
| `harmonicity_estimate_db` | Periodic versus other energy in voiced speech below about 4 kHz | Finds noise that was gated out of the pauses. Breathy or rough voices, fast pitch changes and reverb lower it too. |
| `decay_rt60_estimate_ms` | Time for a 60 dB fall, extrapolated from how speech fades into a pause | Not a room measurement. Soft word endings raise it. Needs a pause after speech and 20 dB of range. `decay_events` counts the pauses used. |
| `leading_silence_ms`, `trailing_silence_ms` | Time before and after audible speech | Reverb and steady noise shift the boundary. |
| `speaking_rate_chars_per_s` | Letters and digits per second from first to last sound, including pauses | Compare it only within one language. |
| `spectrum_db` | Average tone colour in ten bands up to 2.9 kHz, independent of level | Depends on the spoken sounds, especially in short clips. |

A missing value means that the clip did not allow the measurement. Do not read
it as a pass. Stereo files are measured on their louder channel. For clips over
eight seconds, pitch, harmonicity and tone colour use one-second stretches spread
over the clip, and `voiced_ms` counts only those.

Two hints apply to a single clip: `ACOUSTIC_LOW_SNR` below 25 dB and
`ACOUSTIC_SLOW_DECAY` above 600 ms.

## Voice consistency

Each clip is compared with the other clips of the same voice profile. A hint
appears when a value lies more than 3.5 robust standard deviations from the
profile median and also exceeds a fixed minimum difference.

| Measure | Minimum difference | Direction |
| --- | --- | --- |
| Pitch | 4 semitones, 6 with under one second of voiced speech | Both |
| Tone colour | 3 dB, 5 dB with under one second of voiced speech | Farther from typical |
| Pace | Factor of 1.5 | Both |
| SNR estimate | 12 dB | Noisier |
| Harmonicity | 6 dB | Lower |
| Decay | 300 ms | Longer |

Lines ending in a question mark may rise three more semitones. In our test the
same voice measured 197 and 205 Hz in statements and 230 Hz in a question,
which is about two semitones apart and well inside the range.

A measure with fewer than six usable clips returns `not_enough_data` with its
median and range, but no hints. Clips with under 0.4 seconds of voiced speech
are left out of the pitch, harmonicity and tone colour comparison.
`ACOUSTIC_PROFILE_SPREAD` means that the clips vary too much to single one out,
for example because two voices are mixed.

These measures do not identify a speaker. Two people with similar pitch and
tone colour look consistent, and an expressive performance can look like an
outlier. `SpeakerEmbedder` in `qc/consistency.py` is an optional interface for
a local speaker model. Studio does not include or download one.

We also mixed clips of three real voices with a lowered clip minimum. Every
half-and-half mix raised `ACOUSTIC_PROFILE_SPREAD`. A single foreign clip was
flagged in five of six combinations. The miss was an elderly woman at 188 Hz among
clips of a man whose own median ranged from 92 to 126 Hz. That man's four clips
raised the spread hint on their own, so the hint does not prove a mixed voice.

In a bake-off, every item has its own voice. Only the takes of one item are
compared, so the usual three seeds return `not_enough_data` with the pitch
range between takes.

## Accuracy and cost

Generated test signals at 24, 44.1 and 48 kHz stayed within 0.1% for steady
pitch and 0.2 dB for 5 to 60 dB SNR. Decay times of 200 to 1,200 ms came out
within 7%. Voiced speech is harder. With white noise added to three real clips,
the SNR estimate was at most 1.5 dB high. Noise at 20 dB SNR stretched
one decay estimate from 98 to 449 ms, so check the SNR before trusting the decay.
Artificial reverb of 1,000 ms on the same clips read 924 to 974 ms, and 771 to
865 ms when it was 15 dB quieter.

Analysis runs in pure Python and is therefore a separate command. On a busy
12-core Linux host, the three clips of 3.3 to 3.9 seconds took about 0.15 seconds
each in one process. Three processes averaged 0.08 seconds per clip. Projects with
at least 16 clips use the parallel jobs from `--workers`. In a bake-off with 72
synthetic samples and three jobs, it added about 25 seconds to a 75 second run.
Python 3.11 lacks a fast built-in used for the correlation and takes longer.
