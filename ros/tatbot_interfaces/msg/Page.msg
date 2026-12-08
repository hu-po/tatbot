# A page pose, published by tatbot_bridge on /tatbot/page. The page frame is ros/README.md section 3's
# page/<pattern_id>: origin at the page centre, x right, y toward the top of the page,
# z out of the surface. The bridge also broadcasts it as the tf frame page/<pattern_id>.

uint8 SOURCE_MEASURED=1   # externally measured pose this turn
uint8 SOURCE_LOST=2       # external measurement lost; pose is the last measured one
uint8 SOURCE_FIXED=3      # page_source fixed: the nominal pose from stack.yaml (mock, bench fallback)

string pattern_id         # "fixed_<arm>" for SOURCE_FIXED
string print_id           # optional physical instance id; "" if unknown
bool identity_verified
geometry_msgs/PoseWithCovarianceStamped pose  # parent_from_page; header.frame_id "world" or "<arm>/base_link" (fixed);
                                              # header.stamp = capture time; covariance row-major (x y z rx ry rz), m^2 and rad^2
float64 translation_sigma_m
float64 rotation_sigma_rad
uint8 source              # SOURCE_*
string support_json       # optional support metadata JSON ("" for fixed)
