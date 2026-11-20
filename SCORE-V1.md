# Score V1

The main scoring algorithms can be found inside of `scorer.py`. The current iteration of the score is restricted to English songs, and does not capture nuanced singing such as verbrato or melodic purcussion (scat, humming, yodelling, etc). The scoring system can be broken down into three main components:

- Melody -> Does the melody match the original song?
- Tempo -> Is the singing done on time?
- Lyrics -> Are the correct words being sung?

## Final score calculation
Each of the three aspects are assigned a fixed weight, 

## Pre-processing
Both the reference and the singer's audio are parsed through `demucs` to isolate the vocals. These audio files are then loaded and further processed using `librosa`.

### Octave alignment
A preliminary median is determined from the list of differences to determine if an octave alignment is required. This is to account for various vocal ranges of singers, and it prevents penalization for not singing the song at the same octave as the reference. Note this is different to singing at a different key, which is still something that will be penalized.

## Melody
`librosa` obtains the fundamental frequencies from the audio files and then converts them from frequencies to MIDI. If you passed this MIDI through to music software such as GarageBand, you will find that the tune lines up well with the melody.

Once an offset is applied to this, each frequency in the singer list is matched with a frequency in the reference using a time frame. Any extra frequencies that are not matched with each other are then discarded. The differences are then collected for each value.

Each key's score is calculated as it's own percentage:
`(6 - melodic_diff)/6`
The magic "6" is there because an octave offset (12 tones) is already done, so each key should only differ by at most 6 tones.
The mean of all these individual ratios is then used to give the final melodic score.

## Tempo
Taking inspiration from OSU! and other simliar rhythm games, tempo is split up into 3 categories: Perfect, good and bad. Each come with their own thresholds for which notes sung fall into which category.
Hard coded bounds:
- Perfect: ±80ms
- Okay: ±150ms
- Bad: Everything else

Calculation:
`(\# Perfect + \# Okay * 0.6) / \# notes sung`
This gives the final score between 0 and 1.

## Lyrics
Lyrics are simply calculated as what percentage of words were sung correctly, with some finer grain analysis on words that are not an exact match. For example "start" and "star" sound similar enough to warrant part marks, which is handled by `SequenceMatcher.ratio()`

## Final breakdown
The final score is given as a weighted average of these three categories:
- Lyrics: 20%
- Melody: 40%
- Tempo: 40%
