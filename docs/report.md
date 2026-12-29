# Net Given Away: Scoring a Goalie's Setup Before the Save (New Hockey Metrics)

A goalie's job starts before the shot. By the time the puck leaves the stick, the goalie has already settled how far out to stand, how square to be and how much of the net to cover. We study that setup in its simplest form: **one shooter against one goalie**. Every play in the data is an unscreened pass and shot: the shooter receives a pass and shoots, with no defenders and nobody blocking the goalie's view. The puck took about 0.28 seconds to arrive, which leaves little time to correct a poor setup. Our metric, **Net Given Away**, scores that setup: how much more net the goalie leaves open than usual from the same spot.

![Figure 1](../assets/figures/fig1_play.png)

**Figure 1.** Shot 12 at release, unscreened like every play in the data. The shaded area is the path from the puck to the net. Only the puck and the goalie are tracked, so the shooter is not drawn.

Setups vary more than they seem to. Shots 61 and 79 were released 3 feet apart against the same goalie. On shot 61, the goalie's body left 50% of the net open. On shot 79, with the goalie lower and one leg along the ice, it left 30%. The shooting spot explains only about 1 of those 20 points. Most of the rest is how the goalie was set.

![Figure 2](../assets/figures/fig2_setups.png)

**Figure 2.** The net as seen from the puck at release on shots 61 and 79. Orange is open net, and it fades where the goalie's body partly covers it. The data has no pads, glove, blocker or stick, so we measure the body alone and the real open net is smaller.

A poor setup is easy to miss when the reaction covers for it. On shot 12, the puck was heading for a spot that was 98% open at release, and 0.23 seconds later the goalie's body had closed it. Reviewing results alone would not flag the play. So **how much net does a goalie give away before the save begins**, and **can it be measured reliably?**

The open net alone can't answer the first question. A shot from a sharp angle usually leaves less net to aim at than one from the middle, however well the goalie is set. Earlier work measures how much net is visible from the puck [1]. We go one step further: is that more or less than we should expect from this spot?

Net Given Away is the share of the net a goalie's body leaves open at release, minus what this goalie usually leaves from the same spot. Shot 61 scores +10.8 and shot 79 scores −7.8. Shot 12 scores +6.1, about a 15-inch square more open than usual. Across the 66 shots we could score, 12 setups stood out: five gave away net and seven were tight. And the score holds up. When we added realistic errors to the tracking, they explained roughly a quarter to a third of the differences between shots. For a coach, it is a short list of setups worth watching again. With more goalies, it could become a way for scouts to compare them.

## 1. How the Score Works

The data holds 81 shots, and we score 66 of them. On the other 15, the puck was hidden for too long to tell when and where it left the stick, so we left them out rather than guess. The tracking needed only light cleaning (see the appendix).

The score takes three steps. We follow shot 12 through each one.

### Step 1: Measure the open net

We place an imaginary camera on the puck at release and look at the net. The goalie's 19 tracked joints are filled out into a simple body with a head, torso, arms and legs. Whatever part of the net the body doesn't hide is open.

> **Open net (%)** = 100 × (net visible from the puck ÷ whole net)

*Shot 12: 52.43% open.*

We measure at release because any later we'd be measuring the reaction. We look from the puck and not from the shooter's eyes because the puck is what has to find the gap. We use the body alone because equipment isn't tracked, and adding it would mean guessing its size and position on every shot. Shots that missed the net count too, since the setup happens before anyone knows where the puck will go.

### Step 2: Work out what's usual from that spot

The simplest way to know what is usual from a spot is to look at the shots taken near it. The four closest to shot 12, all within 3.5 feet, left 51%, 48%, 52% and 38% of the net open. That's too few to settle it: with shot 15 (the 38%) they average 47%, and without it 50%. And 30 of the 66 shots have fewer than four others that close; three have none.

So we use all 66 shots together and look for the pattern they share. Shots from farther out leave more net open, because the goalie's body hides less of the net from a distance. A step matters more up close than far out: going from 15 to 20 feet opens about 5 more points of net, and going from 35 to 40 feet only about 2.5. Shots from the side leave less, about 3 points for every 10 degrees, because the net looks narrower from there and the same body hides more of it.

![Figure 3](../assets/figures/fig3_spots.png)

**Figure 3.** Where "usual" comes from. Each dot is one shot, placed where it was released and coloured by how much net was open. The usual open net is this pattern, worked out for any spot.

A linear regression finds the pattern that sits closest to all 66 shots at once (formula in the appendix). *For shot 12, it says 46.3%.*

Distance and angle are both needed. When we predicted each shot from a pattern built without it, distance alone explained 49% of the differences in open net, angle alone 56%, and the two together 82%.

### Step 3: Subtract

> **Net Given Away** = open net − usual open net

*Shot 12: 52.4 − 46.3 = **+6.1**.*

A positive score means more net open than usual, and a negative score means less. The net is 24 square feet, so one point is about a quarter of a square foot, or a 6-inch square.

We group the scores with one simple rule:

| Label | Score | Meaning |
| --- | --- | --- |
| **Gave away net** | +4 or more | At least a 12-inch square more open than usual |
| **Typical** | between −4 and +4 | Close to usual |
| **Tight** | −4 or less | At least a 12-inch square less open than usual |

The cut-off of 4 is our choice. It's about 2.5 times the error that joint tracking adds to a score (section 3), and a foot-wide square of net is big enough to matter on the ice.

## 2. What a Session Looks Like

![Figure 4](../assets/figures/fig4_session.png)

**Figure 4.** Every scored setup in the session, as seen from the puck at release. The number is the score. A tight setup can still show plenty of orange, as on shot 33, because each shot is compared with what is usual from its own spot and not with the other pictures. The release point is estimated on 17 of the 66 shots, because the puck was hidden. Three of those stood out: shots 19, 22 and 24.

Of the 66 setups, 54 were typical, 5 gave away net and 7 were tight. That is what makes the score useful after practice: a coach can start with **5 setups instead of 66**. Shots close to the cut-off could go either way: shot 24 only just gave away net (+4.03), and shot 60 only just didn't (+3.93).

The extremes were shot 61 (+10.8) and shot 50 (−9.0). Shot 61 came from the sharpest angle in the session, with only one other shot within 3.5 feet, so the exact size of its score is less certain than most.

The score is only partly about standing in the right place. How far out the goalie stood had almost no link to it (correlation −0.02, where 0 is no link and 1 is a perfect one). Being off the line between the puck and the net had a modest one (0.29), accounting for about 8% of the variation.

## 3. Can We Trust the Score?

A score is only useful if it reflects the goalie, and not the cameras or our own choices.

Tracking is never exact, so we tested how much that matters. We moved every joint by a random, realistic amount (about 1.3 inches in each direction), rescored every shot, and repeated this 50 times. A typical score moved by 1.6 points. Comparing that with how much the scores differ from shot to shot gives the reliability:

$$\text{reliability} = 1 - \frac{\text{variance from joint error}}{\text{variance of the scores}} = 1 - \frac{1.584^2}{3.336^2} = 0.77$$

Variance measures how spread out a set of numbers is. A reliability of 1 would mean joint error plays no part in the differences between shots. Here it explains about 23%. On 17 shots the puck was hidden at release, so the release point is estimated too. Allowing for an error of half a foot to a foot there lowers the reliability to between 0.75 and 0.66.

The score could also reflect the spot and not the goalie. If so, shots released close together would have similar scores. We compared each shot's score with the average of its four nearest neighbours and found no clear link: one this strong would appear by chance about 1 time in 5.

The labels are less steady than the scores, because a shot near ±4 can cross the line with a small change. With joint error added, the 12 shots that stood out kept their label 76% of the time. When we used the goalie's pose from 0.08 seconds earlier, in case the organizers' smoothing had blended in some of the reaction, 9 of the 12 kept it. Pads matter most: with rough equipment shapes added, all 12 kept their direction, but only 7 stayed beyond ±4. A label is a reason to watch the video, not a verdict.

So the score is measured reliably for the body alone. We can't say whether the goalie would score the same next week, because we only have one session.

## 4. Key Action Points: How to Use the Score

**Goalie coaches: choose what to review.** After a session, sort by score and open the setups that gave away net. Put each one beside a tighter setup from a similar spot, as in Figure 2. The conversation starts from a picture of what this same goalie has already done better.

**Goalies: see what the puck sees.** The picture shows which part of the net was open, and from where. That's hard to feel from inside the crease.

**Coaches again: don't let a good reaction hide a poor setup.** Shot 12 was heading high to the glove side, at a spot that was 98% open at release. In 0.23 seconds the goalie's body moved across and left it only 5% open. A review based on results could skip this shot. Net Given Away flags it, because next time the reaction may come late.

![Figure 5](../assets/figures/fig5_response.png)

**Figure 5.** How shot 12's gap closed. Halfway through the flight, the spot the shot was heading for was still 62% open. Open means not covered by the goalie's body, so a glove or pad may have covered the spot sooner.

**Scouts: compare goalies, the next step.** Today "usual" is this goalie's own habit, so something they do on every shot looks typical. With many goalies facing the same kind of unscreened shots, "usual" would become what a typical goalie leaves open from that spot. A score of +5 would then mean 5 points more open than a typical goalie, and a goalie's average score would show whether they give away more or less net than the others. That is the comparison a scout needs. It would take data from many goalies, and each goalie's body size, because our body model uses one size for everyone.

## 5. Limits

The main limit is that we have one goalie and one session. The score compares this goalie with their own usual, so it can't yet say whether that usual is good or bad.

The data also leaves out things that matter on the ice. There is no equipment, so the real open net is smaller than ours, especially low, where pads and stick do the work. There are no goals or saves, so we measure what was offered at release and can't say how many goals a point is worth. Every shot is unscreened, so we can't say how the score behaves with screens, deflections or rebounds. And we had to leave out 15 of the 81 shots because the puck was hidden for too long around release. Those came from farther out, so long range is under-represented.

Some errors are beyond our tests. If the tracking shifted the whole body at once, we wouldn't see it, and the pattern behind "usual" may be simpler than the real one. Some tracked bone lengths also drifted during the session, although the scores showed no clear trend.

More goalies would solve the first of these limits, and goals and saves would let us test whether giving away more net leads to more goals.

## Appendix: Definitions and Data Handling

The data has no event markers, so these definitions are ours.

- **Release:** the first frame where the puck moves faster than 50 ft/s toward the net, traced back to where it began to speed up. That speed separates shots from passes.
- **Hidden releases:** on 17 of the 66 shots the puck was briefly hidden at release. We traced the shot's path back to the point nearest where the puck was last seen, which we estimate is right to within 0.5 to 1 foot. If the puck moved more than 7 feet while hidden, we didn't score the shot. This removed 15 shots.
- **Arrival:** the first moment after release when the puck turns sharply near the goalie, disappears, or passes the goalie's hips.
- **Where a shot was heading:** the puck's last tracked position and velocity before contact, extended to the goal line with gravity.
- **Body model:** limbs are tubes around the lines between joints, the torso is a solid slab, and the head, hands and feet are rounded. Sizes are rough adult values, the same for every shot.
- **Counting the net:** we split the net into 1-inch squares and check whether the body blocks the line from the puck to each one. Squares that look smaller from the puck count less, so sizes in inches are approximate. Squares within about 0.15 feet of the body's edge count as partly covered, because tracking isn't exact.
- **Usual open net:** a linear regression on the 66 shots gives usual = 5.60 + 18.71 × ln(distance) − 0.318 × angle, with distance in feet from the centre of the net and angle in degrees (0 is straight in front). For shot 12, from 24.5 feet and 60.3 degrees, that is 5.6 + 59.9 − 19.2 = 46.3%. We use the logarithm because plain distance scored the closest and farthest shots too low, and predicted unseen shots slightly worse (80% against 82%).
- **Tracking error:** bones don't change length, so any change in tracked length is error. The median was 0.11 feet per joint. With a larger error (0.15 feet), reliability drops to 0.59.
- **Cleaning:** joints more than 5 feet from the centre of the body are removed as glitches, and joints tracked below the ice are raised to the surface. We never fill in missing joints or change the puck data.

**Code:** https://github.com/miguelmendesduarte/big-data-cup-2027

**Reference**

[1] Iaboni et al. (2025). *Position Paper: New Views of Shots – Towards Measures of Net Visibility and Reachability.* LINHAC 2025. https://ecp.ep.liu.se/index.php/linhac/article/view/1209
