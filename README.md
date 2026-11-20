# Score-e-oke

A personal Python prototype for scoring karaoke performances out of 100. A singer performs with a backing track; the prototype compares the recording against a prepared reference song.

The final score will combine three independently evaluated components:

1. **Melody accuracy** — whether the sung pitch follows the reference melody.
2. **Tempo accuracy** — whether vocal events occur at the intended time.
3. **Lyric accuracy** — whether the expected words are sung rather than only hummed.

The component weights and final `/100` formula are intentionally undecided.

## Resources
`SCORE-V1.md`: Explains the current scoring system used.