# Score V1

The main scoring algorithms can be found inside of `scorer.py`. The current iteration of the score is restricted to English songs, and does not capture nuanced singing such as verbrato or melodic purcussion (scat, humming, yodelling, etc). The scoring system can be broken down into three main components:

- Melody -> Does the melody match the original song?
- Tempo -> Is the singing done on time?
- Lyrics -> Are the correct words being sung?

## Final score calculation
Each of the three aspects are assigned a fixed weight, 

## Pre-processing
Both the reference and the singer's audio are parsed through `demucs` to isolate the vocals. These audio files are then loaded and further processed using `librosa`.

## Melody
`librosa` obtains the fundamental frequencies from the audio files and then converts them from frequencies to MIDI. If you passed this MIDI through to music software such as GarageBand, you will find that the tune lines up well with the melody.

Once an offset is applied to this, each frequency in the singer list is matched with a frequency in the reference using a time frame. Any extra frequencies that are not matched with each other are then discarded. The differences are then collected for each value.

### Octave alignment
A preliminary median is determined from the list of differences to determine if an octave alignment is required. This is to account for various vocal ranges of singers, and it prevents penalization for not singing the song at the same octave as the reference. Note this is different to singing at a different key, which is still something that will be penalized.

